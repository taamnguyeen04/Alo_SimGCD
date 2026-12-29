"""Trich dac trung part tu patch token cua DINOv2 ViT-B/14 GOC (khong train, khong co gradient).
Ra file: <out>/<data>_parts_ep0.npz, cung thu tu dong voi file CLS da cache.
Tam part chi hoc tu anh D_L + D_U, KHONG dung nhan, KHONG dung Test.
Chay thu:  python 01_extract_parts.py --data aircraft --limit 64
Chay that: python 01_extract_parts.py --data aircraft
"""
import argparse, os, sys, time
sys.dont_write_bytecode = True
from argparse import Namespace
from copy import deepcopy
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--data", choices=["aircraft", "scars"], required=True)
ap.add_argument("--gcd-root", default=r"D:\gcd-hosts")
ap.add_argument("--aircraft-root", default=r"D:\data\fgvc_aircraft\fgvc-aircraft-2013b", help="thu muc chua data/images")
ap.add_argument("--cars-root", default=r"D:\data\car")
ap.add_argument("--out", default="parts_out")
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--workers", type=int, default=2)
ap.add_argument("--limit", type=int, default=0, help=">0: chi lay it anh de thu may, khong luu file that")
ap.add_argument("--random-weights", action="store_true", help="chi de thu code khi khong co trong so")
a = ap.parse_args()
out_dir = Path(a.out).resolve()                        # chi tao thu muc trong tien trinh chinh: tren Windows cac worker nap lai file nay
if __name__ == "__main__": out_dir.mkdir(parents=True, exist_ok=True)
os.environ["SIMGCD_AIRCRAFT_ROOT"] = a.aircraft_root
os.environ["SIMGCD_SCARS_ROOT"] = a.cars_root
_off = Path(a.gcd_root) / "BaCon" / "dinov2_offline"    # ban DINOv2 co san tren may, khong tai mang
if (_off / "dinov2_repo" / "hubconf.py").is_file():
    os.environ.setdefault("SIMGCD_DINO_REPO", str(_off / "dinov2_repo"))
    os.environ.setdefault("SIMGCD_DINO_WEIGHTS", str(_off / "checkpoints" / "dinov2_vitb14_pretrain.pth"))
REPO = Path(a.gcd_root) / "research_redesign" / "a6000_worktree"
os.chdir(REPO); sys.path.insert(0, str(REPO))          # chi doc, khong ghi gi vao day

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from backbone_adapter import forward_backbone_tokens, load_backbone
from data.augmentations import get_transform
from data.get_datasets import get_class_splits, get_datasets

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
REF = {"aircraft": Path(a.gcd_root) / "research_redesign/evidence/ijcai_step23_modal/dr_bacon_air_s0_60ep_lr00/final_features.npz",
       "scars": Path(a.gcd_root) / "research_redesign/scratch/ijcai_audit/ep0_cache/cars_ir10_ep0_dinov2.npz"}[a.data]
MS = (3, 8)              # 3 = so slot cua ProtoTail, 8 = ban chinh da dang ky truoc
TAU = 0.07               # nhiet do attention, giong LatentPartModule
SAMPLE = 32              # so patch lay ngau nhien moi anh de hoc tam part


class Remap:
    def __init__(self, m): self.m = dict(m)
    def __call__(self, x): return self.m[int(x)]


def build():
    _, tf = get_transform("imagenet", image_size=224, args=Namespace(image_size=224, interpolation=3, crop_pct=0.875))
    s = Namespace(dataset_name=a.data, prop_train_labels=0.5, seed=0, imb_ratio=10, use_ssb_splits=True)
    s = get_class_splits(s); K = len(s.train_classes); C = K + len(s.unlabeled_classes)
    _, test, unl, ds = get_datasets(a.data, tf, tf, s)
    rm = Remap({int(c): i for i, c in enumerate(list(s.train_classes) + list(s.unlabeled_classes))})
    lab = deepcopy(ds["train_labelled"]); lab.transform = tf
    for d in (lab, unl, test): d.target_transform = rm
    return {"lab": lab, "du": unl, "test": test}, K, C


def loader(d):
    if a.limit: d = Subset(d, range(min(a.limit, len(d))))
    return DataLoader(d, batch_size=a.batch, shuffle=False, num_workers=a.workers, pin_memory=DEV.type == "cuda")


@torch.inference_mode()
def tokens(bb, d):
    for b in loader(d):
        x = b[0].to(DEV, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV.type == "cuda"):
            cls, p, _ = forward_backbone_tokens(bb, x)
        yield F.normalize(cls.float(), dim=-1), F.normalize(p.float(), dim=-1), np.asarray(b[1]).reshape(-1).astype(np.int64)


@torch.inference_mode()
def kmeans(x, k, it=50, seed=0):           # spherical k-means, x da tru trung binh va chuan hoa
    g = torch.Generator().manual_seed(seed); c = [x[torch.randint(len(x), (1,), generator=g).item()]]
    for _ in range(k - 1):                 # k-means++
        d = (1 - x @ torch.stack(c).T).min(1).values.clamp_min(0); c.append(x[torch.multinomial(d.cpu(), 1, generator=g).item()])
    c = torch.stack(c)
    for _ in range(it):
        z = (x @ c.T).argmax(1); n = torch.zeros_like(c).index_add_(0, z, x); keep = torch.bincount(z, minlength=k) == 0; n[keep] = c[keep]; c = F.normalize(n, dim=-1)
    return c, torch.bincount(z, minlength=k).float() / len(x)


def main():
    t0 = time.time(); sets, K, C = build(); print("so anh", {k: len(v) for k, v in sets.items()}, "K", K, "C", C, "thiet bi", DEV, flush=True)
    ref = np.load(REF)
    bb = load_backbone("dinov2_vitb14", pretrained=not a.random_weights).to(DEV).eval()
    for p in bb.parameters(): p.requires_grad = False
    g = torch.Generator().manual_seed(0); bag = []
    for k in ("lab", "du"):                # luot 1: chi D_L + D_U, khong nhan
        for _, p, _ in tokens(bb, sets[k]):
            i = torch.rand(p.shape[:2], generator=g).argsort(1)[:, :SAMPLE].to(p.device); bag.append(torch.gather(p, 1, i[..., None].expand(-1, -1, p.shape[-1])).reshape(-1, p.shape[-1]).cpu())
    X = torch.cat(bag).to(DEV); mu = X.mean(0); X = F.normalize(X - mu, dim=-1)
    cen, share = zip(*[kmeans(X, m) for m in MS]); del X, bag
    for m, s in zip(MS, share): print(f"M={m} ty le patch moi part", np.round(s.cpu().numpy(), 3), flush=True)
    out = dict(num_known=K, num_classes=C, patch_mean=mu.cpu().numpy(), **{f"centres_M{m}": c.cpu().numpy() for m, c in zip(MS, cen)}); ok = True
    for k, key in (("lab", "lab"), ("du", "du"), ("test", "test")):   # luot 2: gop patch thanh part
        cls, mean, ys, parts = [], [], [], {m: [] for m in MS}
        for c0, p, y in tokens(bb, sets[k]):
            q = F.normalize(p - mu, dim=-1); cls.append(c0.cpu()); mean.append(F.normalize(p.mean(1), dim=-1).half().cpu()); ys.append(y)
            for m, c in zip(MS, cen):
                A = torch.softmax(torch.einsum("bnd,md->bmn", q, c) / TAU, -1); parts[m].append(F.normalize(torch.einsum("bmn,bnd->bmd", A, p), dim=-1).half().cpu())
        cls = torch.cat(cls).numpy(); y = np.concatenate(ys); n = len(y); rc = ref["x_" + key][:n].astype(np.float32); rc = rc / np.linalg.norm(rc, axis=1, keepdims=True); cos = (cls * rc).sum(1)
        same = np.array_equal(y, ref["y_" + key][:n]) and (a.limit > 0 or n == len(ref["y_" + key]))
        print(f"[KIEM TRA {k}] n={n} nhan trung thu tu cache: {same} | cos CLS voi cache: min {cos.min():.4f} trung vi {np.median(cos):.4f}", flush=True)
        ok &= same and np.median(cos) > .99 and np.quantile(cos, .01) > .95
        out.update({f"y_{key}": y, f"mean_{key}": torch.cat(mean).numpy(), **{f"M{m}_{key}": torch.cat(v).numpy() for m, v in parts.items()}})
    if DEV.type == "cuda": print("VRAM cao nhat (GB)", round(torch.cuda.max_memory_allocated() / 1e9, 2))
    print("thoi gian (giay)", round(time.time() - t0), "| KIEM TRA CHUNG:", "DAT" if ok else "KHONG DAT")
    if a.limit: print("Chay thu, khong luu."); return
    if not ok: sys.exit("KHONG LUU: thu tu dong hoac CLS khong khop cache. Dung lai va bao cho Tam.")
    f = out_dir / f"{a.data}_parts_ep0.npz"; np.savez(f, **out); print("da luu", f, round(f.stat().st_size / 1e6), "MB")


if __name__ == "__main__":
    main()
