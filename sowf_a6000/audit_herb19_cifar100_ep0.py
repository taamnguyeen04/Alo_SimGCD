"""Fast 0-Retrain A6000 Audit on Herbarium-19 (683 classes, natural LT) & CIFAR-100-LT (IR=50 & IR=100, BaCon splits).

Extracts frozen DINOv2 ViT-B/14 embeddings once (cached to out_dir/*.npz), then evaluates:
  {RAW, PLDA_L, Hyb50} x {KM, Cap-Ward, EB-Ward} + Oracle NC + 10-NN on BOTH Held-Out Test AND D_U (3 seeds).
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import tempfile
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backbone_adapter import load_backbone
from config import cifar_100_root
from data.augmentations import get_transform
from data.cifar import CustomCIFAR100
from data.get_datasets import get_class_splits, get_datasets
from sowf_a6000.eval_suite import eval_locked_3seed

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class _DictRemap:
    def __init__(self, mapping: Dict[int, int]) -> None:
        self.mapping = dict(mapping)

    def __call__(self, x: int) -> int:
        return self.mapping[int(x)]


def _normalize_cifar_root(root: str, target_subfolder: str = "cifar-100-python") -> str:
    """Handle both root/cifar-100-python/train and flat root/train layouts cleanly."""
    clean = str(root).rstrip("/\\")
    if clean.endswith(target_subfolder):
        return os.path.dirname(clean)
    if os.path.isdir(os.path.join(clean, target_subfolder)):
        return clean
    if os.path.isfile(os.path.join(clean, "train")) and os.path.isfile(os.path.join(clean, "test")):
        proxy_dir = os.path.join(tempfile.gettempdir(), f"sowf_cifar_proxy_{os.getpid()}")
        sub_dir = os.path.join(proxy_dir, target_subfolder)
        os.makedirs(proxy_dir, exist_ok=True)
        if not os.path.exists(sub_dir):
            try:
                os.symlink(clean, sub_dir, target_is_directory=True)
            except Exception:
                shutil.copytree(clean, sub_dir)
        return proxy_dir
    return clean


@torch.no_grad()
def extract_cls(backbone: torch.nn.Module, ds, batch_size: int = 256, num_workers: int = 8):
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(DEVICE.type == "cuda"))
    feats, tgts = [], []
    for batch in loader:
        imgs = batch[0].to(DEVICE, non_blocking=True)
        labels = batch[1]
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            cls = backbone(imgs)
        feats.append(F.normalize(cls.float(), dim=-1).cpu().numpy())
        tgts.append(np.asarray(labels.cpu() if torch.is_tensor(labels) else labels, dtype=np.int64).reshape(-1))
    return np.concatenate(feats, axis=0).astype(np.float32), np.concatenate(tgts, axis=0).astype(np.int64)


def run_herbarium19(backbone: torch.nn.Module, out_dir: Path) -> Dict:
    cache = out_dir / "herbarium19_dinov2_ep0.npz"
    if cache.is_file():
        print(f"[CACHE HIT] {cache}", flush=True)
        d = np.load(cache)
        xl, yl, xu, yu, xt, yt = d["x_lab"], d["y_lab"], d["x_du"], d["y_du"], d["x_test"], d["y_test"]
        C, K = int(d["num_classes"]), int(d["num_known"])
    else:
        t0 = time.time()
        s_args = argparse.Namespace(dataset_name="herbarium_19", prop_train_labels=0.5, interpolation=3, crop_pct=0.875, image_size=224)
        s_args = get_class_splits(s_args)
        _, test_tf = get_transform("imagenet", image_size=224, args=s_args)
        _, test_ds, du_ds, dsets = get_datasets("herbarium_19", test_tf, test_tf, s_args)
        remap = _DictRemap({int(cls): i for i, cls in enumerate(list(s_args.train_classes) + list(s_args.unlabeled_classes))})
        lab_ds = deepcopy(dsets["train_labelled"])
        lab_ds.transform = test_tf
        for ds in (lab_ds, du_ds, test_ds):
            ds.target_transform = remap
        K = len(s_args.train_classes)
        C = K + len(s_args.unlabeled_classes)
        xl, yl = extract_cls(backbone, lab_ds)
        xu, yu = extract_cls(backbone, du_ds)
        xt, yt = extract_cls(backbone, test_ds)
        np.savez_compressed(cache, x_lab=xl, y_lab=yl, x_du=xu, y_du=yu, x_test=xt, y_test=yt, num_classes=np.int64(C), num_known=np.int64(K))
        print(f"[HERB-19] Extracted C={C} K={K} D_L={len(xl)} D_U={len(xu)} Test={len(xt)} in {time.time()-t0:.1f}s", flush=True)

    ev = eval_locked_3seed(xl, yl, xu, yu, xt, yt, C=C, K=K, seeds=(0, 1, 2), include_hyb50=True)
    return {"benchmark": "Herbarium19_ep0_naturalLT", "C": C, "K": K, "n_lab": len(xl), "n_du": len(xu), "n_test": len(xt), **ev}


def run_cifar100_lt(backbone: torch.nn.Module, out_dir: Path, imb_ratio: int) -> Dict:
    cache = out_dir / f"cifar100_k80_imb{imb_ratio}_dinov2_ep0.npz"
    C, K = 100, 80
    if cache.is_file():
        print(f"[CACHE HIT] {cache}", flush=True)
        d = np.load(cache)
        xl, yl, xu, yu, xt, yt = d["x_lab"], d["y_lab"], d["x_du"], d["y_du"], d["x_test"], d["y_test"]
        C, K = int(d["num_classes"]), int(d["num_known"])
    else:
        t0 = time.time()
        s_args = argparse.Namespace(interpolation=3, crop_pct=0.875)
        _, test_tf = get_transform("imagenet", image_size=224, args=s_args)
        c_root = _normalize_cifar_root(cifar_100_root)
        tr_full = CustomCIFAR100(root=c_root, train=True, transform=test_tf, download=False)
        te_full = CustomCIFAR100(root=c_root, train=False, transform=test_tf, download=False)
        sp_dir = REPO_ROOT / "data_uq_idxs_bacon" / f"cifar100_k80_imb{imb_ratio}"

        def _load_idx(fn: str) -> np.ndarray:
            obj = torch.load(sp_dir / fn, map_location="cpu", weights_only=False)
            return np.asarray(obj.tolist() if torch.is_tensor(obj) else list(obj), dtype=np.int64)

        lk = _load_idx("l_k_uq_idxs.pt")
        uk = _load_idx("unl_k_uq_idxs.pt")
        un = _load_idx("unl_unk_uq_idxs.pt")
        du = np.concatenate([uk, un], axis=0)

        # Explicitly remap Known -> 0..K-1 and Novel -> K..C-1 from the actual split targets
        all_targets = np.asarray(tr_full.targets, dtype=np.int64)
        known_cls = sorted(int(c) for c in np.unique(all_targets[lk]))
        novel_cls = sorted(int(c) for c in range(100) if c not in set(known_cls))
        K = len(known_cls)
        C = K + len(novel_cls)
        remap = _DictRemap({cls: i for i, cls in enumerate(known_cls + novel_cls)})
        tr_full.target_transform = remap
        te_full.target_transform = remap

        xl, yl = extract_cls(backbone, Subset(tr_full, lk.tolist()))
        xu, yu = extract_cls(backbone, Subset(tr_full, du.tolist()))
        xt, yt = extract_cls(backbone, te_full)
        np.savez_compressed(cache, x_lab=xl, y_lab=yl, x_du=xu, y_du=yu, x_test=xt, y_test=yt, num_classes=np.int64(C), num_known=np.int64(K))
        print(f"[CIFAR100-IR{imb_ratio}] Extracted C={C} K={K} D_L={len(xl)} D_U={len(xu)} Test={len(xt)} in {time.time()-t0:.1f}s", flush=True)

    ev = eval_locked_3seed(xl, yl, xu, yu, xt, yt, C=C, K=K, seeds=(0, 1, 2), include_hyb50=True)
    return {"benchmark": f"CIFAR100_IR{imb_ratio}_ep0", "C": C, "K": K, "n_lab": len(xl), "n_du": len(xu), "n_test": len(xt), **ev}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(str(REPO_ROOT))

    backbone = load_backbone("dinov2_vitb14", pretrained=True).to(DEVICE).eval()
    rows: List[Dict] = []
    for fn in (
        lambda: run_cifar100_lt(backbone, out_dir, 50),
        lambda: run_cifar100_lt(backbone, out_dir, 100),
        lambda: run_herbarium19(backbone, out_dir),
    ):
        try:
            r = fn()
            rows.append(r)
            print(
                f"  [{r['benchmark']:26s}] TE: RAW_KM={r['raw_te_km']:5.2f} RAW_CW={r['raw_te_cw']:5.2f} "
                f"PLDA_KM={r['plda_te_km']:5.2f} PLDA_CW={r['plda_te_cw']:5.2f} H50_CW={r['hyb50_te_cw']:5.2f} | "
                f"DU Mac: RAW_CW={r['raw_du_cw_mac']:5.2f} P_CW={r['plda_du_cw_mac']:5.2f} H50_CW={r['hyb50_du_cw_mac']:5.2f} | "
                f"DU Mic: RAW_CW={r['raw_du_cw_mic']:5.2f} P_CW={r['plda_du_cw_mic']:5.2f} H50_CW={r['hyb50_du_cw_mic']:5.2f}",
                flush=True,
            )
        except Exception as e:
            import traceback
            print(f"[WARN] Skipped benchmark due to error: {e}", flush=True)
            traceback.print_exc()

    if rows:
        csv_p = out_dir / "herb19_cifar100_ep0_audit.csv"
        with open(csv_p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"Saved {csv_p}", flush=True)


if __name__ == "__main__":
    main()
