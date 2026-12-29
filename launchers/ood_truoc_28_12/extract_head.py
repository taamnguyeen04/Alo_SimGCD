"""Lay dac trung VA dau ra cua cac module ProtoTail da train (dau phan lop, kho prototype co cong Tail-Aware). CHI chay xuoi, KHONG train. Checkpoint chi duoc DOC.

  python extract_head.py --look "D:/data/checkpoints_bacon/C2_model_last.pt" "D:/data/checkpoints_bacon/C3_model_last.pt" ...   xem checkpoint la gi, khong can GPU
  python extract_head.py --limit 64            chay thu 64 anh moi tap, khong luu
  python extract_head.py                       chay that, bo qua file da co

Ra: feats/<ten>.npz voi x_* (CLS nhanh contrastive, da chuan hoa), cls_* (cos cua dau phan lop, C cot), part_* (diem kho prototype, da nhan cong, C cot), y_*.
Diem fuse luc train = cls + 0,5 part, chia nhiet do 0,1.
Kiem tra co san: (1) nhan trung thu tu voi file cu; (2) dac trung trung voi final_features.npz da tai ve; (3) dau phan lop doan dung anh co nhan, neu khong thi thu tu lop bi lech.
"""
import argparse
import math
import os
import sys
import time
from argparse import Namespace
from pathlib import Path

sys.dont_write_bytecode = True
G = Path(r"D:\gcd-hosts")
P = G / "Ke_hoach_y_tuong_1_2"
RUNS = {  # ten: (bo du lieu, checkpoint, file dac trung cu de doi chieu)
    "in100_A": ("in100", P / "ood_truoc_28_12" / "ckpt" / "in100_A.pt", P / "chia_luc_hoc" / "runs" / "chia_s0_in100_A" / "final_features.npz"),
    "c100_A": ("c100", P / "ood_truoc_28_12" / "ckpt" / "c100_A.pt", P / "chia_luc_hoc" / "runs" / "chia_s0_c100_A" / "final_features.npz"),
    "in100_late": ("in100", Path(r"D:\data\checkpoints_bacon\v6\pt_m2_p0_late_pr_in100_s0_v6.pt"), P / "tach_truoc_26_12" / "feats" / "in100_late__global.npz"),
}
ap = argparse.ArgumentParser()
ap.add_argument("--look", nargs="*", default=None)
ap.add_argument("--only", default="")
ap.add_argument("--work", default=str(P / "v14" / "worktree_v8"))
ap.add_argument("--cifar-root", default=r"D:\data\cifar100")
ap.add_argument("--in-root", default=r"D:\data\imagenet100_local")
ap.add_argument("--dino", default=str(G / "BaCon" / "dinov2_offline"))
ap.add_argument("--out", default="feats")
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
OUT = Path(a.out).resolve()

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def strip(m, pre):
    return {k[len(pre):]: v for k, v in m.items() if k.startswith(pre)}


def head_weight(h):
    """Trong so cua lop tuyen tinh co weight_norm (hai cach dat ten cua PyTorch), da nhan do dai g."""
    g = next((v for k, v in h.items() if k.endswith(("last_layer.weight_g", "last_layer.parametrizations.weight.original0"))), None)
    v = next((v for k, v in h.items() if k.endswith(("last_layer.weight_v", "last_layer.parametrizations.weight.original1"))), None)
    if v is None:
        v = next((v for k, v in h.items() if k.endswith("last_layer.weight")), None)
        return None if v is None else v.float()
    return F.normalize(v.float(), dim=1) * g.float()


def load(path):
    """mmap de khong nap ca optimizer vao RAM. Tra ve cac phan can dung, thieu phan nao thi phan do la None."""
    z = torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)
    q = {"epoch": z.get("epoch"), "keys": list(z), "K": None}
    if "cl_backbone" in z:
        q.update(cl=z["cl_backbone"], ce=z.get("ce_backbone"), W=head_weight(z.get("ce_head") or {}))
        pm, pb = z.get("part_module"), z.get("part_bank")
        if pm and pb:
            q.update(queries=pm["queries"], protos=pb["prototypes"], gates=torch.sigmoid(pb["gate_logits"].float()), temp=0.07)
    elif "model" in z:
        m = z["model"]
        q["prefix"] = sorted({k.split(".")[0] for k in m})
        q["cl"] = strip(m, "contrastive_backbone.")
        ce = next((p for p in q["prefix"] if p.endswith("backbone") and p != "contrastive_backbone"), None)
        q["ce"] = strip(m, ce + ".") if ce else None
        hd = [p for p in q["prefix"] if "head" in p and "contrast" not in p and "proj" not in p]
        q["W"] = head_weight({k: v for k, v in m.items() if k.split(".")[0] in hd}) if hd else None
        c = dict((z.get("config") or {}).get("method", {}).get("config", {}) or {})
        if "prototail.parts.queries" in m:
            q.update(queries=m["prototail.parts.queries"], protos=m["prototail.prototypes.prototypes"], gates=torch.sigmoid(m["prototail.prototypes.gate_logits"].float()), temp=float(c.get("attention_temperature", 0.07)))
    return q


def updated(p):
    """Kho khoi tao truc giao; lop nao con vuong goc voi moi lop khac thi EMA chua chay lan nao."""
    p = F.normalize(p.float(), dim=-1)
    g = torch.einsum("amd,bmd->mab", p, p).abs()
    i = torch.arange(len(p))
    g[:, i, i] = 0
    return g.amax((0, 2)) > 1e-3


def describe(path):
    q = load(path)
    print(f"== {path}\n  khoa: {q['keys'][:40]}\n  epoch {q['epoch']}" + (f", nhom trong so {q['prefix']}" if "prefix" in q else ""), flush=True)
    print(f"  nhanh contrastive: {'co' if q.get('cl') else 'KHONG'}, nhanh phan lop: {'co' if q.get('ce') else 'KHONG'}, dau phan lop: {None if q.get('W') is None else tuple(q['W'].shape)}")
    if "protos" in q:
        u = updated(q["protos"])
        print(f"  kho prototype {tuple(q['protos'].shape)}, lop da duoc EMA cap nhat: {int(u.sum())}/{len(u)}, lop cuoi cung da cap nhat: {int(u.nonzero().max()) if u.any() else None}, cong trung binh {q['gates'].mean():.3f}", flush=True)
    return q


class Remap:
    def __init__(self, m): self.m = dict(m)
    def __call__(self, x): return self.m[int(x)]


def build(data):
    from copy import deepcopy
    from data.augmentations import get_transform
    _, tf = get_transform("imagenet", image_size=224, args=Namespace(image_size=224, interpolation=3, crop_pct=0.875))
    if data == "c100":
        from data.cifar import CustomCIFAR100
        if not (Path(a.cifar_root) / "cifar-100-python" / "train").is_file():
            sys.exit(f"KHONG thay {a.cifar_root}\\cifar-100-python\\train. Dung lai, bao Tam, khong tai ve.")
        d = Path(a.work) / "data_uq_idxs_bacon" / "cifar100_k80_imb100"
        lk, uk, un = [[int(i) for i in torch.load(d / f, map_location="cpu", weights_only=False)] for f in ("l_k_uq_idxs.pt", "unl_k_uq_idxs.pt", "unl_unk_uq_idxs.pt")]
        tr, te = CustomCIFAR100(root=a.cifar_root, train=True, transform=tf, download=False), CustomCIFAR100(root=a.cifar_root, train=False, transform=tf, download=False)
        kn = sorted({int(tr.targets[i]) for i in lk})
        rm = Remap({c: i for i, c in enumerate(kn + [c for c in range(100) if c not in set(kn)])})
        tr.target_transform = te.target_transform = rm
        return {"lab": Subset(tr, lk), "du": Subset(tr, uk + un), "test": te}
    from data.get_datasets import get_class_splits, get_datasets
    s = get_class_splits(Namespace(dataset_name="imagenet_100", prop_train_labels=0.5, seed=0, imb_ratio=None, use_ssb_splits=True))
    _, test, unl, ds = get_datasets("imagenet_100", tf, tf, s)
    rm = Remap({int(c): i for i, c in enumerate(list(s.train_classes) + list(s.unlabeled_classes))})
    lab = deepcopy(ds["train_labelled"])
    lab.transform = tf
    for q in (lab, unl, test): q.target_transform = rm
    return {"lab": lab, "du": unl, "test": test}


@torch.inference_mode()
def run(cl, ce, q, d):
    from backbone_adapter import forward_backbone_tokens
    Q, B, A = q["queries"].float().to(DEV), F.normalize(q["protos"].float().to(DEV), dim=-1), q["gates"].float().to(DEV)
    W = None if ce is None else q["W"].to(DEV)
    out = {"x": [], "part": [], "y": [], "cls": []}
    if a.limit: d = Subset(d, range(min(a.limit, len(d))))
    for b in DataLoader(d, batch_size=a.batch, shuffle=False, num_workers=a.workers, pin_memory=DEV.type == "cuda"):
        img = b[0].to(DEV, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV.type == "cuda"):
            c, p, _ = forward_backbone_tokens(cl, img)
            e = forward_backbone_tokens(ce, img)[0] if ce is not None else None
        p = p.float()
        w = torch.softmax(torch.einsum("md,bnd->bmn", Q, p) / (math.sqrt(p.shape[-1]) * q["temp"]), -1)
        r = F.normalize(torch.einsum("bmn,bnd->bmd", w, p), dim=-1)
        out["part"].append(((torch.einsum("bmd,cmd->bcm", r, B) * A).sum(-1) / (A.sum(-1) + 1e-6)).cpu())
        out["x"].append(F.normalize(c.float(), dim=-1).cpu())
        out["y"].append(torch.as_tensor(b[1]).reshape(-1))
        if e is not None: out["cls"].append((F.normalize(e.float(), dim=-1) @ W.T).cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items() if v}


def main():
    if a.look is not None:
        for f in a.look: describe(f)
        return
    os.environ.update(SIMGCD_CIFAR100_ROOT=a.cifar_root, SIMGCD_IMAGENET_ROOT=a.in_root,
                      SIMGCD_DINO_REPO=str(Path(a.dino) / "dinov2_repo"), SIMGCD_DINO_WEIGHTS=str(Path(a.dino) / "checkpoints" / "dinov2_vitb14_pretrain.pth"))
    os.chdir(a.work)
    sys.path.insert(0, a.work)
    from backbone_adapter import load_backbone
    cl, ce = (load_backbone("dinov2_vitb14", pretrained=False).to(DEV).eval() for _ in range(2))
    sets, bad = {}, []
    for n, (data, f, ref) in RUNS.items():
        if a.only and n not in a.only.split(","): continue
        if (OUT / f"{n}.npz").is_file() and not a.limit:
            print(f"[BO QUA] {n}: da co file", flush=True)
            continue
        if not Path(f).is_file():
            print(f"[THIEU] {f}", flush=True)
            bad.append(n)
            continue
        t0, q = time.time(), describe(f)
        if "protos" not in q or not q.get("cl"): sys.exit(f"{n}: checkpoint khong co nhanh contrastive hoac kho prototype")
        has = bool(q.get("ce")) and q.get("W") is not None
        if not has: print(f"  [CANH BAO] {n}: khong tim thay dau phan lop, chi luu x va part. Ghi nhom trong so o tren vao bao cao.", flush=True)
        cl.load_state_dict({k.removeprefix("module."): v for k, v in q["cl"].items()}, strict=True)
        if has: ce.load_state_dict({k.removeprefix("module."): v for k, v in q["ce"].items()}, strict=True)
        if data not in sets: sets[data] = build(data)
        r = {s: run(cl, ce if has else None, q, sets[data][s]) for s in ("lab", "du", "test")}
        with np.load(ref) as z:
            old = {k: z[k] for k in z.files}
        K, C, ok = int(old["num_known"]), int(old["num_classes"]), True
        for s in r:
            m = len(r[s]["y"])
            same = np.array_equal(r[s]["y"], old["y_" + s][:m]) and (a.limit > 0 or m == len(old["y_" + s]))
            cos = float((r[s]["x"] * (old["x_" + s][:m] / np.linalg.norm(old["x_" + s][:m].astype(np.float32), axis=1, keepdims=True))).sum(1).mean())
            ok &= same and cos > 0.98
            print(f"  [KIEM TRA {s}] {m} anh, nhan trung thu tu: {same}, cos voi dac trung cu: {cos:.4f}", flush=True)
        if has:
            z = r["lab"]["cls"]
            acc = 100 * (z[:, :K].argmax(1) == r["lab"]["y"]).mean()
            ok &= acc > 80 and z.shape[1] == C
            print(f"  [KIEM TRA dau phan lop] doan dung anh co nhan trong {K} lop Known: {acc:.1f}%, so cot {z.shape[1]}", flush=True)
        print(f"  kho prototype doan dung anh co nhan: {100 * (r['lab']['part'][:, :K].argmax(1) == r['lab']['y']).mean():.1f}%", flush=True)
        if a.limit:
            print(f"  chay thu xong, {'DAT' if ok else 'KHONG DAT'}, {time.time() - t0:.0f} s. Khong luu.", flush=True)
            continue
        if not ok:
            print(f"  [KHONG LUU] {n}: kiem tra khong dat, xem cac dong tren. Bao Tam.", flush=True)
            bad.append(n)
            continue
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez(OUT / f"{n}.npz", num_known=K, num_classes=C, epoch=str(q["epoch"]),
                 **{f"{h}_{s}": v.astype(np.int64 if h == "y" else np.float16 if h == "x" else np.float32) for s in r for h, v in r[s].items()})
        print(f"  [DA LUU] {OUT / (n + '.npz')}, {time.time() - t0:.0f} s", flush=True)
    print("[XONG]" if not bad else f"[XONG NHUNG THIEU] {bad}", flush=True)


if __name__ == "__main__":
    main()
