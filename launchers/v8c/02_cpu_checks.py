"""CPU-only checks before any GPU money is spent. No real images, no training on the laptop GPU.
  python -u 02_cpu_checks.py --work <...>/v8c/worktree_v8 [--feats <final_features.npz> <final_features.npz> ...] [--only_feats]
A  evidence formula == direct Gaussian density, with leave-one-out
B  v8 trainer with --pe_weight 0 == old trainer (identical features)
C  the new loss changes the backbone, runs through two refreshes, no NaN
D  numbers of refresh() on real saved features, to compare with the request file. The open slot must stay small
"""
import argparse
import importlib
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np
import torch
import torch.nn as nn


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, d))

    def forward(self, x):
        return x + 0.1 * self.mlp(self.norm1(x)) + 0.1 * x.mean(1, keepdim=True)


class TinyViT(nn.Module):
    def __init__(self, d=768):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, d, 8, 8)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d))
        self.blocks = nn.ModuleList([Block(d) for _ in range(12)])
        self.norm = nn.LayerNorm(d)
        self.num_register_tokens = 0

    def prepare_tokens_with_masks(self, x, masks=None):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        return torch.cat([self.cls_token.expand(len(x), -1, -1), x], 1)


class Fake(torch.utils.data.Dataset):
    def __init__(self, y, pat, uq, seed):
        g = torch.Generator().manual_seed(seed)
        self.y, self.uq_idxs = [int(t) for t in y], np.asarray(uq)
        self.x = pat[torch.tensor(self.y)] + 0.8 * torch.randn(len(y), 3, 16, 16, generator=g)
        self.transform = self.target_transform = None

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x, y = self.x[i], self.y[i]
        return self.transform(x) if self.transform else x, self.target_transform[y] if isinstance(self.target_transform, dict) else (self.target_transform(y) if self.target_transform else y), int(self.uq_idxs[i])


def fakes(mod):
    from copy import deepcopy
    from data.data_utils import MergedDataset
    pat = torch.randn(12, 3, 16, 16, generator=torch.Generator().manual_seed(7))
    yl = np.repeat(np.arange(6), [14, 12, 10, 8, 6, 4])
    yu = np.concatenate([yl, np.repeat(np.arange(6, 12), [28, 22, 18, 14, 10, 6])])
    lab, unl = Fake(yl, pat, np.arange(len(yl)), 1), Fake(yu, pat, np.arange(len(yl), len(yl) + len(yu)), 2)
    test = Fake(np.repeat(np.arange(12), 8), pat, np.arange(96), 3)
    tr = lambda x: x + 0.3 * torch.randn_like(x)
    te = lambda x: x

    def get_datasets(name, train_tf, test_tf, s_args):
        a, b, c, t = deepcopy(lab), deepcopy(unl), deepcopy(unl), deepcopy(test)
        a.transform = b.transform = train_tf
        c.transform = t.transform = test_tf
        return MergedDataset(a, b), t, c, {"train_labelled": deepcopy(a)}

    def splits(s_args):
        s_args.train_classes, s_args.unlabeled_classes = range(6), range(6, 12)
        return s_args

    def bb(*_, **__):
        torch.manual_seed(5)
        return TinyViT()

    mod.get_datasets, mod.get_class_splits, mod.load_backbone = get_datasets, splits, bb
    mod.get_transform = lambda *_, **__: (tr, te)


def run(mod, out, name, extra, epochs):
    fakes(mod)
    sys.argv = ["x", "--run_name", name, "--dataset", "aircraft", "--imb_ratio", "10", "--epochs", str(epochs), "--batch_size", "32",
                "--num_workers", "0", "--lr", "0.05", "--eval_epochs", str(epochs), "--out_root", str(out), "--srd_weight", "2.0", "--sowf_mode",
                "dual_pow", "--sowf_refresh", "10", "--anchor_alpha", "0.0", "--adaptive_srd", "--overwrite"] + extra
    cwd = os.getcwd()
    mod.main()
    os.chdir(cwd)
    return np.load(Path(out) / name / "final_features.npz"), json.loads((Path(out) / name / "summary.json").read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--feats", nargs="*", default=[])
    ap.add_argument("--only_feats", action="store_true", help="skip B and C (slow)")
    a = ap.parse_args()
    work = Path(a.work).resolve()
    feats = [Path(f).resolve() for f in a.feats]
    sys.path.insert(0, str(work))
    pev = importlib.import_module("sowf_a6000.proto_evidence")
    assert Path(pev.__file__).resolve().parent.parent == work, f"wrong module loaded: {pev.__file__}"
    ok = {}

    rng = np.random.default_rng(0)
    x, lam = rng.normal(size=(9, 5)), np.array([9.0, 3.0, 1.0, 0.5, 0.1])
    p = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])
    own = np.eye(4)[p]
    got = pev.evidence(x, own.T @ x, own.sum(0), lam, own)
    ref = np.zeros((9, 4))
    for i in range(9):
        for k in range(4):
            m = [j for j in range(9) if p[j] == k and j != i]
            n, s = len(m), x[m].sum(0) if m else np.zeros(5)
            mu, va = lam * s / (1 + n * lam), 1 + lam / (1 + n * lam)
            ref[i, k] = -0.5 * ((x[i] - mu) ** 2 / va + np.log(va)).sum()
    ok["A evidence formula"] = bool(np.allclose(got, ref))
    print("A max error", np.abs(got - ref).max())

    if not a.only_feats:
        old, new = importlib.import_module("sowf_a6000.train_bacon_killtest"), importlib.import_module("sowf_a6000.train_bacon_v8")
        with tempfile.TemporaryDirectory(prefix="v8 check ") as td:
            gap = lambda u, v: max(float(np.abs(u[k] - v[k]).max()) for k in ("x_lab", "x_du", "x_test"))
            f0, _ = run(old, td, "old", [], 1)
            f1, _ = run(new, td, "v8_off", ["--pe_weight", "0"], 1)
            ok["B pe_weight 0 = old trainer"] = gap(f0, f1) < 1e-5
            print("B max feature difference, old vs v8 with weight 0:", gap(f0, f1), flush=True)
            f2, _ = run(new, td, "v8_on1", ["--pe_weight", "0.6"], 1)
            f3, s3 = run(new, td, "v8_on", ["--pe_weight", "0.6", "--pe_pull", "ood_u"], 11)
            log = s3["proto_evidence"]["log"]
            print("C feature change caused by the new loss after 1 epoch:", gap(f1, f2), "| after 11 epochs vs 1:", gap(f2, f3))
            print("C log", log, flush=True)
            ok["C new loss reaches the backbone, two refreshes, no NaN"] = (
                gap(f1, f2) > 1e-7 and gap(f2, f3) > 1e-4 and len(log) == 2 and all(np.isfinite(v) for r in log for v in r.values())
                and bool(np.isfinite(f3["x_test"]).all()))
            for f in (f0, f1, f2, f3):
                f.close()

    for f in feats:
        with np.load(f) as z:
            xl, yl, xu, k, c = z["x_lab"], z["y_lab"], z["x_du"], int(z["num_known"]), int(z["num_classes"])
        for pull in ("all", "ood", "ood_u"):
            r = pev.ProtoEvidence(k, c, pull=pull).refresh(xl, yl, xu, seed=0)
            print("D", pull, f.parent.name, json.dumps(r), flush=True)
            if pull == "all":
                ok[f"D open slot below 20% on {f.parent.name}"] = r["open_mass"] < 0.2
    print("\n".join(f"[{'PASS' if v else 'FAIL'}] {k}" for k, v in ok.items()))
    sys.exit(0 if all(ok.values()) else 1)


if __name__ == "__main__":
    main()
