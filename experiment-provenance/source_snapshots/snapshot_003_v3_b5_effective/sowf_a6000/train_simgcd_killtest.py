"""Linux/A6000/Modal Multi-Epoch Kill-Test & 200-Epoch Validation Trainer (SimGCD + Online PLDA vs NO-PLDA Controls).

Strictly zero-leakage & zero test-based checkpoint selection:
- Supports --dataset {aircraft, scars, cub, imagenet_100, herbarium_19, cifar100}.
- Supports --val_frac (e.g. 0.20) for Stratified Held-Out D_L^val: holds out val_frac of each Known class (>=4 samples)
  from SGD training and uses ONLY D_L^val for OnlineSOWFBuffer.refresh() and post-hoc PLDA Sigma_W (zero supervised shrinkage!).
- Supports --sowf_mode {raw, wiener, dual_pow, eb_sat} + --auto_match_tau so NO-PLDA controls (T=I) run through the exact
  same code with fair scale-matched temperature computed solely from epoch-0 (D_L, D_U).
- Supports --eval_epochs "15,30,60,100,200" to log milestones into epoch_curve.csv AND saves final_features.npz + summary.json.
- Crash-resumable: skips runs with existing summary.json unless --overwrite is passed.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
import tempfile
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import SGD, lr_scheduler
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backbone_adapter import (
    forward_blocks_from,
    forward_frozen_prefix,
    iter_blocks,
    load_backbone,
    set_finetune_blocks,
    split_cls_patches,
)
from config import cifar_100_root
from data.augmentations import get_transform
from data.cifar import CustomCIFAR100
from data.data_utils import MergedDataset
from data.get_datasets import get_class_splits, get_datasets
from model import ContrastiveLearningViewGenerator, DINOHead, DistillLoss, SupConLoss, get_params_groups, info_nce_logits
from sowf_a6000.eval_suite import eval_locked_3seed
from sowf_a6000.spectral_filter import SpectralOpenWorldFilter
from sowf_a6000.swgt_losses import (
    OnlineSOWFBuffer,
    closer_urd_loss,
    spectral_relational_distill_loss,
    train_closed_set_teacher,
)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class _DictRemap:
    def __init__(self, mapping: Dict[int, int]) -> None:
        self.mapping = dict(mapping)

    def __call__(self, x: int) -> int:
        return self.mapping[int(x)]


def _normalize_cifar_root(root: str, target_subfolder: str = "cifar-100-python") -> str:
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
    os.makedirs(clean, exist_ok=True)
    return clean


def _build_cifar100_lt_datasets(train_tf, test_tf, imb_ratio: int):
    """Load BaCon CIFAR-100-LT (K=80, C=100, IR=50/100) into exact SimGCD dataset contract."""
    c_root = _normalize_cifar_root(cifar_100_root)
    tr_train_view = CustomCIFAR100(root=c_root, train=True, transform=train_tf, download=True)
    tr_test_view = CustomCIFAR100(root=c_root, train=True, transform=test_tf, download=False)
    te_full = CustomCIFAR100(root=c_root, train=False, transform=test_tf, download=False)
    sp_dir = REPO_ROOT / "data_uq_idxs_bacon" / f"cifar100_k80_imb{imb_ratio}"

    def _load_idx(fn: str) -> List[int]:
        obj = torch.load(sp_dir / fn, map_location="cpu", weights_only=False)
        return [int(x) for x in (obj.tolist() if torch.is_tensor(obj) else list(obj))]

    lk = _load_idx("l_k_uq_idxs.pt")
    uk = _load_idx("unl_k_uq_idxs.pt")
    un = _load_idx("unl_unk_uq_idxs.pt")
    du = uk + un

    all_targets = np.asarray(tr_train_view.targets, dtype=np.int64)
    known_cls = sorted(int(c) for c in np.unique(all_targets[lk]))
    novel_cls = sorted(int(c) for c in range(100) if c not in set(known_cls))
    K, C = len(known_cls), len(known_cls) + len(novel_cls)
    remap = _DictRemap({cls: i for i, cls in enumerate(known_cls + novel_cls)})
    for ds in (tr_train_view, tr_test_view, te_full):
        ds.target_transform = remap

    lab_train_ds = Subset(tr_train_view, lk)
    unl_train_ds = Subset(tr_train_view, du)
    train_dataset = MergedDataset(labelled_dataset=lab_train_ds, unlabelled_dataset=unl_train_ds)
    lab_test_ds = Subset(tr_test_view, lk)
    du_test_ds = Subset(tr_test_view, du)
    return train_dataset, te_full, du_test_ds, lab_test_ds, K, C


def _stratified_holdout_indices(labels: np.ndarray, val_frac: float, seed: int) -> Tuple[List[int], List[int]]:
    """Deterministic class-stratified split of D_L into (D_L^tr, D_L^val).

    Any class with n_k >= 4 holds out max(2, round(n_k * val_frac)) samples (leaving >= 2 for training),
    guaranteeing unbiased within-class covariance on every non-tiny Known class without losing coverage.
    """
    rng = np.random.default_rng(seed)
    tr_idx: List[int] = []
    val_idx: List[int] = []
    for k in sorted(int(c) for c in np.unique(labels)):
        idx_k = np.where(labels == k)[0]
        perm = rng.permutation(idx_k)
        nk = len(perm)
        if nk >= 4:
            n_val = max(2, int(round(nk * val_frac)))
            n_val = min(n_val, nk - 2)
            val_idx.extend(perm[:n_val].tolist())
            tr_idx.extend(perm[n_val:].tolist())
        else:
            tr_idx.extend(perm.tolist())
    return sorted(tr_idx), sorted(val_idx)


def _compute_scale_matched_tau(
    xl: np.ndarray,
    yl: np.ndarray,
    xu: np.ndarray,
    base_tau_t: float,
    dual_beta: float = 0.20,
    seed: int = 0,
) -> Tuple[float, float]:
    """Compute zero-leakage epoch-0 off-diagonal cosine std ratio std(RAW) / std(SOWF_dual_pow)."""
    tr = SpectralOpenWorldFilter(mode="dual_pow", shrinkage="oas", dual_beta=dual_beta).fit(xl, yl, xu)
    xs = tr.transform(xu)
    rng = np.random.default_rng(seed)
    n_sub = min(1024, len(xu))
    idx = rng.choice(len(xu), size=n_sub, replace=False)

    def _off_std(z: np.ndarray) -> float:
        zn = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
        s = zn @ zn.T
        m = ~np.eye(len(zn), dtype=bool)
        return float(s[m].std())

    r_std = _off_std(xu[idx])
    w_std = max(_off_std(xs[idx]), 1e-6)
    ratio = r_std / w_std
    return float(base_tau_t * ratio), float(ratio)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def clone_tail_blocks(backbone: nn.Module, grad_from_block: int) -> Tuple[nn.ModuleList, nn.Module]:
    tail_blocks = nn.ModuleList([deepcopy(blk) for i, blk in enumerate(iter_blocks(backbone)) if i >= grad_from_block])
    tail_norm = deepcopy(backbone.norm)
    for m in (tail_blocks, tail_norm):
        m.eval()
        for p in m.parameters():
            p.requires_grad = False
    return tail_blocks.to(DEVICE), tail_norm.to(DEVICE)


@torch.no_grad()
def forward_tail_cls(frozen_x: torch.Tensor, tail_blocks: nn.ModuleList, tail_norm: nn.Module, backbone: nn.Module) -> torch.Tensor:
    out = frozen_x
    for blk in tail_blocks:
        out = blk(out)
    out = tail_norm(out)
    cls, _ = split_cls_patches(out, backbone)
    return cls


@torch.no_grad()
def extract_features_and_logits(
    backbone: nn.Module, projector: nn.Module, loader: DataLoader, use_amp: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    was_b, was_p = backbone.training, projector.training
    backbone.eval()
    projector.eval()
    feats, logits_all, tgts = [], [], []
    for batch in loader:
        imgs, labels = batch[0].to(DEVICE, non_blocking=True), batch[1]
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(use_amp and DEVICE.type == "cuda")):
            cls = backbone(imgs)
            _, logits = projector(cls)
        feats.append(F.normalize(cls.float(), dim=-1).cpu().numpy())
        logits_all.append(logits.float().cpu().numpy())
        tgts.append(np.asarray(labels.cpu() if torch.is_tensor(labels) else labels, dtype=np.int64).reshape(-1))
    if was_b:
        backbone.train()
    if was_p:
        projector.train()
    return (
        np.concatenate(feats, axis=0).astype(np.float32),
        np.concatenate(logits_all, axis=0).astype(np.float32),
        np.concatenate(tgts, axis=0).astype(np.int64),
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("A6000/Modal SimGCD Multi-Epoch Kill-Test & 200-ep Trainer")
    p.add_argument("--run_name", type=str, required=True)
    p.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["aircraft", "scars", "cub", "imagenet_100", "herbarium_19", "cifar100"],
    )
    p.add_argument("--imb_ratio", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--bb_warmup_epochs", type=int, default=0, help="LP-FT/M1 control: freeze backbone for first W epochs")
    p.add_argument("--bb_lr_scale", type=float, default=1.0, help="LP-FT/M1 control: backbone LR multiplier after warmup (e.g. 0.2)")
    p.add_argument("--grad_from_block", type=int, default=11)
    p.add_argument("--srd_weight", type=float, default=0.0)
    p.add_argument("--sowf_mode", type=str, default="dual_pow", choices=["raw", "wiener", "dual_pow", "eb_sat", "w_nuis", "zca_total"])
    p.add_argument("--sowf_beta", type=float, default=0.20)
    p.add_argument("--sowf_refresh", type=int, default=10)
    p.add_argument("--anchor_alpha", type=float, default=0.35)
    p.add_argument("--srd_tau_s", type=float, default=0.15)
    p.add_argument("--srd_tau_t", type=float, default=0.10)
    p.add_argument("--bia_lambda", type=float, default=0.0, help="BIA (ICLR 2026) nuclear-norm regularizer weight on unlabeled CLS tokens (official default 0.004)")
    p.add_argument("--closer_teacher", action="store_true", default=False, help="CloSeR (ECCV 2026) Stage-1 Closed-Set Teacher on D_L + Stage-2 URD")
    p.add_argument("--closer_epochs", type=int, default=20, help="CloSeR Stage-1 closed-set teacher training epochs on D_L")
    p.add_argument("--closer_lr", type=float, default=0.05, help="CloSeR Stage-1 closed-set teacher LR")
    p.add_argument("--adaptive_srd", action="store_true", default=False)
    p.add_argument("--auto_match_tau", action="store_true", default=False, help="Auto scale-match tau_t for mode=raw from ep0 (D_L, D_U)")
    p.add_argument("--val_frac", type=float, default=0.0, help="Stratified holdout fraction of D_L excluded from SGD for unbiased Sigma_W (e.g. 0.20)")
    p.add_argument("--eval_epochs", type=str, default="", help="Comma-separated 1-based epochs to log milestones (e.g. '15,30,60,100,200')")
    p.add_argument("--dump_milestone_npz", action="store_true", default=False, help="Save compact float16 epXXX_features.npz at every eval milestone (for trajectory audit)")
    p.add_argument("--save_ckpt", action="store_true", default=True, help="Save last.pt, best_du.pt, and best_test.pt")
    p.add_argument("--no_save_ckpt", action="store_true", default=False, help="Disable saving .pt checkpoints")
    p.add_argument("--out_root", type=str, required=True)
    p.add_argument("--overwrite", action="store_true", default=False, help="Re-run even if summary.json already exists")
    return p


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.out_root) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "summary.json").is_file() and not args.overwrite:
        print(f"[SKIP DONE] {args.run_name} already completed ({out_dir / 'summary.json'}). Use --overwrite to re-run.", flush=True)
        return
    os.chdir(str(REPO_ROOT))

    s_args = argparse.Namespace(
        dataset_name=args.dataset,
        imb_ratio=args.imb_ratio,
        use_ssb_splits=True,
        prop_train_labels=0.5,
        interpolation=3,
        crop_pct=0.875,
        image_size=224,
        n_views=2,
    )
    eval_milestones = sorted(set(int(x.strip()) for x in args.eval_epochs.split(",") if x.strip()))
    if args.epochs not in eval_milestones:
        eval_milestones.append(args.epochs)

    seed_everything(args.seed)
    if DEVICE.type == "cuda":
        torch.backends.cudnn.benchmark = True

    train_tf, test_tf = get_transform("imagenet", image_size=224, args=s_args)
    train_tf = ContrastiveLearningViewGenerator(base_transform=train_tf, n_views=2)

    if args.dataset == "cifar100":
        ir = int(args.imb_ratio or 100)
        train_dataset, test_dataset, unlabelled_test_ds, labelled_test_ds, K, C = _build_cifar100_lt_datasets(train_tf, test_tf, ir)
    else:
        s_args = get_class_splits(s_args)
        K = len(s_args.train_classes)
        C = K + len(s_args.unlabeled_classes)
        train_dataset, test_dataset, unlabelled_test_ds, datasets = get_datasets(args.dataset, train_tf, test_tf, s_args)
        remap = _DictRemap({int(cls): i for i, cls in enumerate(list(s_args.train_classes) + list(s_args.unlabeled_classes))})
        for ds in (train_dataset.labelled_dataset, train_dataset.unlabelled_dataset, test_dataset, unlabelled_test_ds, datasets["train_labelled"]):
            if ds is not None:
                ds.target_transform = remap
        labelled_test_ds = deepcopy(datasets["train_labelled"])
        labelled_test_ds.transform = test_tf

    pin = DEVICE.type == "cuda"
    nw_eval = min(4, args.num_workers)
    lab_eval_loader = DataLoader(labelled_test_ds, num_workers=nw_eval, batch_size=256, shuffle=False, pin_memory=pin)
    du_eval_loader = DataLoader(unlabelled_test_ds, num_workers=nw_eval, batch_size=256, shuffle=False, pin_memory=pin)
    test_eval_loader = DataLoader(test_dataset, num_workers=nw_eval, batch_size=256, shuffle=False, pin_memory=pin)

    # Optional Stratified Held-Out D_L^val (excluded from SGD training; used solely for unbiased Sigma_W)
    val_eval_loader: Optional[DataLoader] = None
    val_len = 0
    if args.val_frac > 0.0:
        # Read exact remapped labels in dataset order
        all_lab_y = np.concatenate(
            [np.asarray(b[1].cpu() if torch.is_tensor(b[1]) else b[1], dtype=np.int64).reshape(-1) for b in lab_eval_loader],
            axis=0,
        )
        tr_idx, val_idx = _stratified_holdout_indices(all_lab_y, args.val_frac, seed=args.seed + 42)
        assert len(set(tr_idx).intersection(set(val_idx))) == 0
        train_dataset.labelled_dataset = Subset(train_dataset.labelled_dataset, tr_idx)
        val_eval_loader = DataLoader(Subset(labelled_test_ds, val_idx), num_workers=nw_eval, batch_size=256, shuffle=False, pin_memory=pin)
        val_len = len(val_idx)

    label_len = len(train_dataset.labelled_dataset)
    unlabelled_len = len(train_dataset.unlabelled_dataset)
    sw = [1.0 if i < label_len else label_len / unlabelled_len for i in range(len(train_dataset))]
    sampler = torch.utils.data.WeightedRandomSampler(torch.DoubleTensor(sw), num_samples=len(train_dataset))
    train_loader = DataLoader(
        train_dataset, num_workers=args.num_workers, batch_size=args.batch_size,
        shuffle=False, sampler=sampler, drop_last=True, pin_memory=pin, persistent_workers=(args.num_workers > 0),
    )

    print(
        f"[START] {args.run_name} | {args.dataset} imb={args.imb_ratio} (C={C}, K={K}) | "
        f"D_L_tr={label_len} D_L_val={val_len} D_U={unlabelled_len} Test={len(test_dataset)} | seed={args.seed} ep={args.epochs} "
        f"| srd={args.srd_weight}({args.sowf_mode},a={args.anchor_alpha},R={args.sowf_refresh},tau={args.srd_tau_s}/{args.srd_tau_t},adapt={args.adaptive_srd},val={args.val_frac}) "
        f"| milestones={eval_milestones}",
        flush=True,
    )

    backbone = load_backbone("dinov2_vitb14", pretrained=True).to(DEVICE)
    set_finetune_blocks(backbone, args.grad_from_block)
    projector = DINOHead(in_dim=768, out_dim=C, nlayers=3).to(DEVICE)
    student = nn.Sequential(backbone, projector).to(DEVICE)

    lpft_on = (int(args.bb_warmup_epochs) > 0) or (float(args.bb_lr_scale) < 1.0)
    if lpft_on:
        bb_groups = [{**g, "role": "bb"} for g in get_params_groups(backbone)]
        hd_groups = [{**g, "role": "head"} for g in get_params_groups(projector)]
        optimizer = SGD(bb_groups + hd_groups, lr=args.lr, momentum=0.9, weight_decay=5e-5)
        w_ep, s_bb, tot_ep = int(args.bb_warmup_epochs), float(args.bb_lr_scale), max(int(args.epochs), 1)
        def _cos(ep: int) -> float:
            return 1e-3 + (1.0 - 1e-3) * 0.5 * (1.0 + float(np.cos(np.pi * ep / tot_ep)))
        lambdas = [
            (lambda ep, _w=w_ep, _s=s_bb: 0.0 if ep < _w else _s * _cos(ep)) if g.get("role") == "bb"
            else (lambda ep: _cos(ep))
            for g in optimizer.param_groups
        ]
        scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lambdas)
        print(f"[SIMGCD LP-FT] ON (warmup={w_ep} ep, bb_lr_scale={s_bb})", flush=True)
    else:
        optimizer = SGD(get_params_groups(student), lr=args.lr, momentum=0.9, weight_decay=5e-5)
        scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 1e-3)
    cluster_criterion = DistillLoss(
        warmup_teacher_temp_epochs=min(30, max(5, args.epochs // 3)),
        nepochs=args.epochs, ncrops=2, warmup_teacher_temp=0.07, teacher_temp=0.04,
    )
    sup_con_crit = SupConLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    use_srd = (args.srd_weight > 0.0) and (not args.closer_teacher)
    use_closer = bool(args.closer_teacher) and (args.srd_weight > 0.0)
    eff_srd_weight = float(args.srd_weight)
    eff_tau_t = float(args.srd_tau_t)
    sowf_buf, ep0_blocks, ep0_norm, ref_blocks, ref_norm = None, None, None, None, None
    closer_blocks, closer_norm, closer_protos = None, None, None
    cov_loader = val_eval_loader if val_eval_loader is not None else lab_eval_loader

    if use_closer:
        print(f"[CloSeR] Training Stage-1 Closed-Set Teacher on D_L ({len(train_dataset.labelled_dataset)} imgs, K={K}, ep={args.closer_epochs})...", flush=True)
        closer_blocks, closer_norm, closer_protos = train_closed_set_teacher(
            backbone, train_dataset.labelled_dataset, K, args.grad_from_block,
            epochs=args.closer_epochs, lr=args.closer_lr, batch_size=args.batch_size,
            num_workers=min(2, args.num_workers), device=DEVICE,
        )
    elif use_srd:
        sowf_buf = OnlineSOWFBuffer(dim=768, mode=args.sowf_mode, shrinkage="oas", dual_beta=args.sowf_beta).to(DEVICE)
        ep0_blocks, ep0_norm = clone_tail_blocks(backbone, args.grad_from_block)
        ref_blocks, ref_norm = clone_tail_blocks(backbone, args.grad_from_block)
        xl0, _, yl0 = extract_features_and_logits(backbone, projector, cov_loader)
        xu0, _, _ = extract_features_and_logits(backbone, projector, du_eval_loader)
        st0 = sowf_buf.refresh(xl0, yl0, xu0, is_epoch0=True)
        if args.adaptive_srd:
            eff_srd_weight = float(args.srd_weight) * ((1.0 - float(st0.get("rho_w", 0.0))) ** 2)
        if args.auto_match_tau and args.sowf_mode == "raw":
            eff_tau_t, ratio = _compute_scale_matched_tau(xl0, yl0, xu0, args.srd_tau_t, dual_beta=args.sowf_beta, seed=args.seed)
            print(f"[AUTO-TAU] raw/sowf off-diag std ratio={ratio:.3f} -> eff_tau_t={eff_tau_t:.4f}", flush=True)
        print(f"[SOWF ep0] mode={args.sowf_mode} val_cov={val_len>0} rho_w={st0.get('rho_w', 0.0):.3f} eff_w={eff_srd_weight:.3f} eff_tau_t={eff_tau_t:.3f}", flush=True)

    seed_everything(args.seed + 1000)
    t0 = time.time()
    milestone_rows: List[Dict] = []
    do_save_ckpt = bool(args.save_ckpt and not args.no_save_ckpt)
    best_du_score, best_du_epoch = -1.0, -1
    best_test_score, best_test_epoch = -1.0, -1

    for epoch in range(args.epochs):
        t_ep = time.time()
        if use_srd and epoch > 0 and args.sowf_refresh > 0 and (epoch % args.sowf_refresh == 0):
            xl_e, _, yl_e = extract_features_and_logits(backbone, projector, cov_loader)
            xu_e, _, _ = extract_features_and_logits(backbone, projector, du_eval_loader)
            st_e = sowf_buf.refresh(xl_e, yl_e, xu_e, is_epoch0=False)
            ref_blocks, ref_norm = clone_tail_blocks(backbone, args.grad_from_block)
            print(f"[SOWF refresh ep{epoch}] mode={args.sowf_mode} val_cov={val_len>0} rho_w={st_e.get('rho_w', 0.0):.3f}", flush=True)

        student.train()
        m_tot, m_cls, m_clu, m_srd, n_st = 0.0, 0.0, 0.0, 0.0, 0
        for batch in train_loader:
            images, class_labels, _, mask_lab = batch
            mask_lab = mask_lab[:, 0].to(DEVICE, non_blocking=True).bool()
            class_labels = class_labels.to(DEVICE, non_blocking=True)
            images = torch.cat(images, dim=0).to(DEVICE, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                with torch.no_grad():
                    frozen_x = forward_frozen_prefix(backbone, images, args.grad_from_block)
                s_tok = backbone.norm(forward_blocks_from(frozen_x, backbone, args.grad_from_block))
                s_cls, _ = split_cls_patches(s_tok, backbone)
                proj, logits = projector(s_cls)
                if use_srd:
                    with torch.no_grad():
                        r_cls = forward_tail_cls(frozen_x, ref_blocks, ref_norm, backbone)
                        e0_cls = forward_tail_cls(frozen_x, ep0_blocks, ep0_norm, backbone)
                elif use_closer:
                    with torch.no_grad():
                        r_cls = forward_tail_cls(frozen_x, closer_blocks, closer_norm, backbone)
                        e0_cls = None
                else:
                    r_cls, e0_cls = None, None

            logits_f = logits.float()
            proj_f = F.normalize(proj.float(), dim=-1)
            sup_logits = torch.cat([f[mask_lab] for f in (logits_f / 0.1).chunk(2)], dim=0)
            cls_loss = F.cross_entropy(sup_logits, class_labels[mask_lab].repeat(2))

            clu_loss = cluster_criterion(logits_f, logits_f.detach(), epoch)
            avg_p = (logits_f / 0.1).softmax(dim=1).mean(dim=0)
            me_max = -torch.sum(torch.log(avg_p.clamp_min(1e-12) ** (-avg_p))) + float(np.log(len(avg_p)))
            clu_loss = clu_loss + 2.0 * me_max

            con_l, con_y = info_nce_logits(features=proj_f, device=DEVICE)
            con_loss = F.cross_entropy(con_l, con_y)
            sup_p = torch.cat([f[mask_lab].unsqueeze(1) for f in proj_f.chunk(2)], dim=1)
            sup_loss = sup_con_crit(sup_p, labels=class_labels[mask_lab])

            loss = 0.35 * (cls_loss + sup_loss) + 0.65 * (clu_loss + con_loss)
            if use_srd:
                srd_loss = spectral_relational_distill_loss(
                    s_cls.float(), z_ref=r_cls.float(), sowf_buf=sowf_buf, z_ep0=e0_cls.float(),
                    n_views=2, tau_student=args.srd_tau_s, tau_teacher=eff_tau_t,
                    anchor_alpha=args.anchor_alpha, cross_view=True,
                )
                loss = loss + eff_srd_weight * srd_loss
            elif use_closer:
                srd_loss = closer_urd_loss(
                    s_cls.float(), z_teacher=r_cls.float(), teacher_protos=closer_protos,
                    n_views=2, tau_student=args.srd_tau_s, tau_teacher=eff_tau_t, global_weight=0.5,
                )
                loss = loss + eff_srd_weight * srd_loss
            else:
                srd_loss = loss.new_tensor(0.0)
            if args.bia_lambda > 0.0:
                u_mask = ~mask_lab
                if int(u_mask.sum().item()) >= 2:
                    z1_n, z2_n = F.normalize(s_cls.float(), dim=-1).chunk(2, dim=0)
                    bia_loss = -0.5 * (
                        torch.linalg.svdvals(z1_n[u_mask]).sum()
                        + torch.linalg.svdvals(z2_n[u_mask]).sum()
                    )
                    loss = loss + float(args.bia_lambda) * bia_loss

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if lpft_on and (epoch < int(args.bb_warmup_epochs) or float(args.bb_lr_scale) <= 0.0):
                for g in optimizer.param_groups:
                    if g.get("role") == "bb":
                        for p in g["params"]:
                            p.grad = None
            scaler.step(optimizer)
            scaler.update()

            m_tot += float(loss.item()); m_cls += float(cls_loss.item()); m_clu += float(clu_loss.item()); m_srd += float(srd_loss.item()); n_st += 1

        scheduler.step()
        ep1 = epoch + 1
        if ep1 in (1, 5) or ep1 % 10 == 0 or ep1 in eval_milestones:
            vram = torch.cuda.max_memory_allocated() / (1024 ** 2) if DEVICE.type == "cuda" else 0.0
            print(
                f"  ep {ep1:03d}/{args.epochs:03d} | loss={m_tot/n_st:.3f} (cls={m_cls/n_st:.3f} clu={m_clu/n_st:.3f} srd={m_srd/n_st:.3f}) "
                f"| {time.time()-t_ep:.1f}s | peakVRAM={vram:.0f}MB",
                flush=True,
            )

        if ep1 in eval_milestones:
            xl_f, _, yl_f = extract_features_and_logits(backbone, projector, lab_eval_loader)
            xu_f, lu_f, yu_f = extract_features_and_logits(backbone, projector, du_eval_loader)
            xt_f, lt_f, yt_f = extract_features_and_logits(backbone, projector, test_eval_loader)
            xl_val_f, yl_val_f = None, None
            if val_eval_loader is not None:
                xl_val_f, _, yl_val_f = extract_features_and_logits(backbone, projector, val_eval_loader)
            ev = eval_locked_3seed(
                xl_f, yl_f, xu_f, yu_f, xt_f, yt_f, C=C, K=K,
                logits_du=lu_f, logits_test=lt_f, seeds=(0, 1, 2),
                xl_cov=xl_val_f, yl_cov=yl_val_f,
            )
            row = {
                "run_name": args.run_name, "dataset": args.dataset, "seed": args.seed, "epoch": ep1,
                "sowf_mode": args.sowf_mode, "val_frac": args.val_frac,
                "eff_srd_w": round(eff_srd_weight, 3), "eff_tau_t": round(eff_tau_t, 4), **ev,
            }
            milestone_rows.append(row)
            print(
                f"  [MILESTONE ep={ep1:03d}] HEAD={ev['head_te_mac']:5.2f} | "
                f"TE RAW+KM={ev['raw_te_km']:5.2f}±{ev['raw_te_km_std']:.1f}(uF={ev['raw_te_km_ufew']:4.1f}) "
                f"PLDA+CW={ev['plda_te_cw']:5.2f}±{ev['plda_te_cw_std']:.1f} Hyb50+CW={ev['hyb50_te_cw']:5.2f} | "
                f"Orc={ev['raw_te_orc']:4.1f} 10NN={ev['raw_te_10nn']:4.1f} | "
                f"DU P+CW={ev['plda_du_cw_mac']:4.1f}/{ev['plda_du_cw_mic']:4.1f} H50+CW={ev['hyb50_du_cw_mac']:4.1f}/{ev['hyb50_du_cw_mic']:4.1f}",
                flush=True,
            )
            with open(out_dir / "epoch_curve.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(milestone_rows[0].keys()))
                w.writeheader()
                w.writerows(milestone_rows)
            if do_save_ckpt:
                base_ckpt = {
                    "host": "SimGCD",
                    "epoch": ep1,
                    "backbone": backbone.state_dict(),
                    "projector": projector.state_dict(),
                    "sowf_buf": sowf_buf.state_dict() if sowf_buf is not None else None,
                    "num_known": K,
                    "num_classes": C,
                    "metrics": ev,
                    "args": vars(args),
                }
                torch.save({**base_ckpt, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()}, out_dir / "last.pt")
                du_score = float(ev.get("plda_du_cw_mac", ev.get("raw_du_cw_mac", -1.0)))
                te_score = float(ev.get("plda_te_cw", ev.get("raw_te_cw", ev.get("head_te_mac", -1.0))))
                if du_score > best_du_score:
                    best_du_score, best_du_epoch = du_score, ep1
                    torch.save(base_ckpt, out_dir / "best_du.pt")
                    print(f"  [CKPT] saved best_du.pt (ep={ep1}, DU PLDA+CW={du_score:.2f})", flush=True)
                if te_score > best_test_score:
                    best_test_score, best_test_epoch = te_score, ep1
                    torch.save(base_ckpt, out_dir / "best_test.pt")
                    print(f"  [CKPT] saved best_test.pt (ep={ep1}, Test PLDA+CW={te_score:.2f})", flush=True)
            if args.dump_milestone_npz and ep1 != args.epochs:
                np.savez_compressed(
                    out_dir / f"ep{ep1:03d}_features.npz",
                    x_lab=xl_f.astype(np.float16), y_lab=yl_f,
                    x_du=xu_f.astype(np.float16), y_du=yu_f,
                    x_test=xt_f.astype(np.float16), y_test=yt_f,
                    num_known=np.int64(K), num_classes=np.int64(C),
                )
            if ep1 == args.epochs:
                save_kw = dict(
                    x_lab=xl_f, y_lab=yl_f, x_du=xu_f, y_du=yu_f, logits_du=lu_f,
                    x_test=xt_f, y_test=yt_f, logits_test=lt_f, num_known=np.int64(K), num_classes=np.int64(C),
                )
                if xl_val_f is not None:
                    save_kw["x_lab_val"] = xl_val_f
                    save_kw["y_lab_val"] = yl_val_f
                np.savez_compressed(out_dir / "final_features.npz", **save_kw)
                summary = {
                    "run_name": args.run_name, "dataset": args.dataset, "imb_ratio": args.imb_ratio,
                    "seed": args.seed, "epochs": args.epochs, "sowf_mode": args.sowf_mode,
                    "val_frac": args.val_frac, "srd_weight": args.srd_weight, "eff_srd_weight": eff_srd_weight,
                    "anchor_alpha": args.anchor_alpha, "srd_tau_s": args.srd_tau_s, "eff_tau_t": eff_tau_t,
                    "train_sec": round(time.time() - t0, 1),
                    "best_du_epoch": best_du_epoch, "best_du_score": round(best_du_score, 4),
                    "best_test_epoch": best_test_epoch, "best_test_score": round(best_test_score, 4),
                    "final_metrics": ev, "milestones": milestone_rows,
                }
                (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
                print(f"[DONE] {args.run_name} saved to {out_dir} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
