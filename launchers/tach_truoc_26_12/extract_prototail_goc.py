"""Lay dac trung tu checkpoint ProtoTail goc de thu y "chia Known/Novel truoc". CHI chay xuoi, KHONG train.
Checkpoint chi duoc DOC. Moi file ra nam trong --out.

Hai dang checkpoint:
  goc   model_last.pt cua ban ProtoTail goc / BaCon (khoa cl_backbone, part_module, part_bank)
  v6    pt_m2_p0_*_v6.pt (khoa model: contrastive_backbone.*, prototail.*)
Ra moi checkpoint: <ten>__global.npz  (CLS cua nhanh contrastive)
                   <ten>__concat.npz  ([CLS || part], hai nua cung trong so; chi khi co part)
Khoa: x_lab y_lab x_du y_du x_test y_test num_known num_classes, them proto_lab/du/test khi kho prototype da duoc cap nhat.
Kiem tra co san: thu tu nhan khop final_features.npz cu; k-means tren Test khop so ghi trong checkpoint.

  python extract_prototail_goc.py --limit 64          chay thu, khong luu
  python extract_prototail_goc.py                     chay that (bo qua file da co)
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
CK = Path(r"D:\data\checkpoints_bacon")
V14 = G / "Ke_hoach_y_tuong_1_2" / "v14"
RUNS = {  # ten: (bo du lieu, dang, duong dan tinh tu --ckpt-root)
    "c100_full": ("c100", "goc", "cifar100_full_imb100/outputs/experiments/bacon_cifar100_Full_imb100/checkpoints/model_last.pt"),
    "c100_base": ("c100", "goc", "cifar100_base_imb100/outputs/experiments/bacon_cifar100_Base_imb100/checkpoints/model_last.pt"),
    "in100_full": ("in100", "goc", "imagenet100_full_imb20/outputs/experiments/bacon_imagenet100_Full_imb20/checkpoints/model_last.pt"),
    "in100_base": ("in100", "goc", "imagenet100_base_imb20/outputs/experiments/bacon_imagenet100_Base_imb20/checkpoints/model_last.pt"),
    "in100_late": ("in100", "v6", "v6/pt_m2_p0_late_pr_in100_s0_v6.pt"),
}
SIZES = {"c100": (3788, 5966, 10000, 80), "in100": (3166, 9039, 5000, 50)}
ap = argparse.ArgumentParser()
ap.add_argument("--only", default="", help="vai ten, cach nhau bang dau phay, de trong dau ngoac kep")
ap.add_argument("--ckpt-root", default=str(CK))
ap.add_argument("--work", default=str(V14 / "worktree_v8"))
ap.add_argument("--cifar-root", default=r"D:\data\cifar100")
ap.add_argument("--in-root", default=r"D:\data\imagenet100_local")
ap.add_argument("--dino", default=str(G / "BaCon" / "dinov2_offline"))
ap.add_argument("--ref-c100", default=str(V14 / "runs_r14" / "modal" / "v14_c100ir100_s0_100ep_dino1" / "final_features.npz"))
ap.add_argument("--ref-in100", default=str(V14 / "runs_r14" / "modal" / "v14_in100_s0_100ep_dino1" / "final_features.npz"))
ap.add_argument("--out", default="feats")
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
OUT = Path(a.out).resolve()
os.environ.update(SIMGCD_CIFAR100_ROOT=a.cifar_root, SIMGCD_IMAGENET_ROOT=a.in_root,
                  SIMGCD_DINO_REPO=str(Path(a.dino) / "dinov2_repo"), SIMGCD_DINO_WEIGHTS=str(Path(a.dino) / "checkpoints" / "dinov2_vitb14_pretrain.pth"))
os.chdir(a.work)
sys.path.insert(0, a.work)

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


def load(kind, path):
    """Chi lay cac trong so can dung. mmap de khong nap ca optimizer vao RAM."""
    z = torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)
    if kind == "goc":
        need = {"cl_backbone", "epoch"}
        if not need <= set(z): sys.exit(f"{path}: khac dang mong doi, co cac khoa {sorted(z)[:30]}")
        q = {"bb": z["cl_backbone"], "epoch": int(z["epoch"]), "log": [z.get(k) for k in ("current_all", "current_old", "current_new")], "temp": 0.07, "topk": 0}
        pm, pb = z.get("part_module"), z.get("part_bank")
        if pm: q.update(queries=pm["queries"], protos=pb["prototypes"], gates=torch.sigmoid(pb["gate_logits"].float()))
    else:
        if "model" not in z: sys.exit(f"{path}: khac dang mong doi, co cac khoa {sorted(z)[:30]}")
        m, pre = z["model"], "contrastive_backbone."
        bb = {k[len(pre):]: v for k, v in m.items() if k.startswith(pre)}
        if not bb: sys.exit(f"{path}: khong co {pre}*, khoa dau: {list(m)[:12]}")
        c = dict((z.get("config") or {}).get("method", {}).get("config", {}) or {})
        print("  cau hinh ProtoTail trong checkpoint:", {k: c[k] for k in sorted(c) if any(w in k for w in ("slot", "temperature", "gate", "detach", "start", "lambda", "warm"))}, flush=True)
        q = {"bb": bb, "epoch": int(z.get("epoch", -1)), "log": [None] * 3, "temp": float(c.get("attention_temperature", 0.07))}
        if "prototail.parts.queries" in m:
            q.update(queries=m["prototail.parts.queries"], protos=m["prototail.prototypes.prototypes"], gates=torch.sigmoid(m["prototail.prototypes.gate_logits"].float()))
    return q


def bank_state(p):
    """Kho khoi tao truc giao. Neu cac prototype van vuong goc voi nhau thi EMA chua chay lan nao."""
    p = F.normalize(p.float(), dim=-1)
    g = torch.einsum("amd,bmd->mab", p, p).abs()
    i = torch.arange(len(p))
    g[:, i, i] = 0
    return g.amax((0, 2)) > 1e-3          # tung lop: da duoc cap nhat hay chua


@torch.inference_mode()
def run(bb, q, d, K, upd):
    from backbone_adapter import forward_backbone_tokens
    out = {k: [] for k in ("cls", "cat", "goc", "proto", "y", "norm")}
    part = "queries" in q
    if part: Q, P, A = q["queries"].float().to(DEV), F.normalize(q["protos"].float().to(DEV), dim=-1), q["gates"].to(DEV)
    if a.limit: d = Subset(d, range(min(a.limit, len(d))))
    for b in DataLoader(d, batch_size=a.batch, shuffle=False, num_workers=a.workers, pin_memory=DEV.type == "cuda"):
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV.type == "cuda"):
            c, p, _ = forward_backbone_tokens(bb, b[0].to(DEV, non_blocking=True))
        c, p = c.float(), p.float()
        cn = F.normalize(c, dim=-1)
        out["cls"].append(cn.cpu())
        out["norm"].append(c.norm(dim=-1).cpu())
        out["y"].append(torch.as_tensor(b[1]).reshape(-1))
        if part:
            w = torch.softmax(torch.einsum("md,bnd->bmn", Q, p) / (math.sqrt(p.shape[-1]) * q["temp"]), -1)
            r = F.normalize(torch.einsum("bmn,bnd->bmd", w, p), dim=-1)
            s = (torch.einsum("bmd,cmd->bcm", r, P) * A).sum(-1) / (A.sum(-1) + 1e-6)
            g = A[s.argmax(-1)]
            pool = (r * g[..., None]).sum(1) / (g.sum(1, keepdim=True) + 1e-6)
            out["goc"].append(F.normalize(torch.cat([c, pool], -1), dim=-1).cpu())       # dung nhu test() cua ban goc
            out["cat"].append(F.normalize(torch.cat([cn, F.normalize(pool, dim=-1)], -1), dim=-1).cpu())
            if upd[:K].all(): out["proto"].append(s[:, :K].max(1).values.cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items() if v}


def km_acc(x, y, K, C):
    from scipy.optimize import linear_sum_assignment
    from sklearn.cluster import KMeans
    p = KMeans(n_clusters=C, random_state=0, n_init=10).fit(x).labels_
    w = np.zeros((C, C), int)
    np.add.at(w, (p, y), 1)
    r, c = linear_sum_assignment(-w)
    hit = np.zeros(C, int)
    hit[r] = c
    ok = hit[p] == y
    return 100 * ok.mean(), 100 * ok[y < K].mean(), 100 * ok[y >= K].mean()


def main():
    from backbone_adapter import load_backbone
    if not a.limit: OUT.mkdir(parents=True, exist_ok=True)
    sets, bad = {}, []
    names = [n for n in RUNS if not a.only or n in a.only.split(",")]
    bb = load_backbone("dinov2_vitb14", pretrained=False).to(DEV).eval()
    for n in names:
        data, kind, rel = RUNS[n]
        nl, nu, nt, K = SIZES[data]
        C, t0, f = 100, time.time(), Path(a.ckpt_root) / rel
        if (OUT / f"{n}__global.npz").is_file() and not a.limit:
            print(f"[BO QUA] {n}: da co file", flush=True)
            continue
        if not f.is_file():
            print(f"[THIEU] {f}", flush=True)
            bad.append(n)
            continue
        q = load(kind, f)
        print(f"== {n}: {f.name}, epoch {q['epoch']}, part {'co' if 'queries' in q else 'khong'}", flush=True)
        bb.load_state_dict({k.removeprefix("module."): v for k, v in q["bb"].items()}, strict=True)
        upd = bank_state(q["protos"]) if "protos" in q else torch.zeros(C, dtype=torch.bool)
        if "protos" in q: print(f"  kho prototype da duoc EMA cap nhat: Known {int(upd[:K].sum())}/{K}, Novel {int(upd[K:].sum())}/{C - K}; cong trung binh Known {q['gates'][:K].mean():.3f}, Novel {q['gates'][K:].mean():.3f}", flush=True)
        if data not in sets: sets[data] = build(data)
        r = {s: run(bb, q, sets[data][s], K, upd) for s in ("lab", "du", "test")}
        if a.limit:
            print(f"  chay thu: {({s: v['cls'].shape for s, v in r.items()})}, do dai CLS trung vi {np.median(r['test']['norm']):.1f}, {time.time() - t0:.0f} s. Khong luu.", flush=True)
            continue
        ref, ok = np.load(a.ref_c100 if data == "c100" else a.ref_in100), True
        for s, want in (("lab", nl), ("du", nu), ("test", nt)):
            same = len(r[s]["y"]) == want and np.array_equal(r[s]["y"], ref["y_" + s])
            ok &= same
            print(f"  [KIEM TRA {s}] {len(r[s]['y'])} anh, nhan trung thu tu file cu: {same}", flush=True)
        if not ok:
            print(f"  KHONG LUU {n}: thu tu anh khong khop. Bao Tam.", flush=True)
            bad.append(n)
            continue
        got = km_acc(r["test"].get("goc", r["test"]["cls"]), r["test"]["y"], K, C)
        print("  [KIEM TRA k-means Test, cach cham cua ban goc] tinh lai All/Old/New " + "/".join(f"{v:.1f}" for v in got) + " | ghi trong checkpoint " + "/".join("-" if v is None else f"{float(v) * (100 if float(v) <= 1 else 1):.1f}" for v in q["log"]), flush=True)
        if "goc" in r["test"]:
            cs = (r["test"]["goc"][:, :768] * r["test"]["cls"]).sum(1)
            print(f"  phan CLS trong vector [CLS || part] cua ban goc: {100 * np.median(cs) ** 2:.2f}% (do dai CLS trung vi {np.median(r['test']['norm']):.1f})", flush=True)
        for w, key in (("global", "cls"), ("concat", "cat")):
            if key not in r["test"]: continue
            z = {f"{h}_{s}": r[s][g].astype(np.float16 if h == "x" else np.int64) for s in r for h, g in (("x", key), ("y", "y"))}
            if "proto" in r["test"]: z.update({"proto_" + s: r[s]["proto"].astype(np.float32) for s in r})
            np.savez(OUT / f"{n}__{w}.npz", num_known=K, num_classes=C, epoch=q["epoch"], **z)
        print(f"  da luu, {time.time() - t0:.0f} s", flush=True)
    print("XONG." if not bad else f"XONG NHUNG THIEU: {bad}", flush=True)


if __name__ == "__main__":
    main()
