"""Self-contained Linux/A6000 Cross-Host Trainer: BaCon (NeurIPS 2023) + SW-GCD vs NO-PLDA Controls.

Supports all 6 LT-GCD benchmarks: imagenet_100, cifar100, herbarium_19, aircraft, scars, cub.
Saves exact same epoch_curve.csv / final_features.npz / summary.json schema as train_simgcd_killtest.py
so summarize_a6000.py aggregates SimGCD and BaCon side-by-side automatically.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import SGD, lr_scheduler
from torch.utils.data import DataLoader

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
from data.augmentations import get_transform
from data.get_datasets import get_class_splits, get_datasets
from model import ContrastiveLearningViewGenerator, DistillLoss, SupConLoss, get_params_groups, info_nce_logits
from sowf_a6000.bacon_modules import (
    BaConProjectionHead,
    CosineClassifier,
    distribution_logit_adjustment,
    distribution_regularizer,
    estimate_bacon_freqs_gpu,
    estimate_bacon_freqs_parametric,
    soft_pseudo_label_contrastive_loss,
)
from sowf_a6000.eval_suite import eval_locked_3seed
from sowf_a6000.swgt_losses import (
    OnlineSOWFBuffer,
    closer_urd_loss,
    spectral_relational_distill_loss,
    train_closed_set_teacher,
)
from sowf_a6000.train_simgcd_killtest import (
    DEVICE,
    _DictRemap,
    _build_cifar100_lt_datasets,
    _compute_scale_matched_tau,
    clone_tail_blocks,
    forward_tail_cls,
    seed_everything,
)


def clone_trainable_tail(backbone: nn.Module, grad_from_block: int) -> Tuple[nn.ModuleList, nn.Module]:
    tail_blocks, tail_norm = clone_tail_blocks(backbone, grad_from_block)
    tail_blocks.train()
    for p in tail_blocks.parameters():
        p.requires_grad = True
    # Keep tail_norm frozen to match set_finetune_blocks(ce_bb, grad_from_block)
    tail_norm.eval()
    for p in tail_norm.parameters():
        p.requires_grad = False
    return tail_blocks, tail_norm


def build_ema_ce_teacher(
    ce_bb: nn.Module,
    ce_head: CosineClassifier,
    grad_from_block: int,
    num_classes: int,
) -> Tuple[nn.ModuleList, nn.Module, CosineClassifier]:
    """Build frozen EMA copy of CE tail blocks + norm + CosineClassifier (avoids deepcopy on weight_norm)."""
    t_blocks, t_norm = clone_tail_blocks(ce_bb, grad_from_block)
    t_head = CosineClassifier(768, num_classes, norm_last_layer=True).to(DEVICE)
    t_head.load_state_dict(ce_head.state_dict())
    t_head.eval()
    for p in t_head.parameters():
        p.requires_grad = False
    return t_blocks, t_norm, t_head


@torch.no_grad()
def ema_update_ce_teacher(
    t_blocks: nn.ModuleList,
    t_head: nn.Module,
    ce_bb: nn.Module,
    ce_head: nn.Module,
    grad_from_block: int,
    m: float,
) -> None:
    src_blocks = [blk for i, blk in enumerate(iter_blocks(ce_bb)) if i >= grad_from_block]
    for t_blk, s_blk in zip(t_blocks, src_blocks):
        for pt, ps in zip(t_blk.parameters(), s_blk.parameters()):
            if ps.requires_grad:
                pt.mul_(m).add_(ps.detach(), alpha=1.0 - m)
    for pt, ps in zip(t_head.parameters(), ce_head.parameters()):
        if ps.requires_grad:
            pt.mul_(m).add_(ps.detach(), alpha=1.0 - m)


def snapshot_tail(tail_blocks: nn.ModuleList, tail_norm: nn.Module) -> Tuple[nn.ModuleList, nn.Module]:
    sb, sn = deepcopy(tail_blocks).to(DEVICE), deepcopy(tail_norm).to(DEVICE)
    for m in (sb, sn):
        m.eval()
        for p in m.parameters():
            p.requires_grad = False
    return sb, sn


def forward_tail_cls_grad(
    frozen_x: torch.Tensor,
    tail_blocks: nn.ModuleList,
    tail_norm: nn.Module,
    backbone: nn.Module,
) -> torch.Tensor:
    out = frozen_x
    for blk in tail_blocks:
        out = blk(out)
    out = tail_norm(out)
    cls, _ = split_cls_patches(out, backbone)
    return cls


@torch.no_grad()
def extract_bacon_feats_and_logits(
    ce_bb: nn.Module,
    ce_head: nn.Module,
    cl_tail_blocks: nn.ModuleList,
    cl_tail_norm: nn.Module,
    loader: DataLoader,
    grad_from_block: int = 11,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    was_b = ce_bb.training
    ce_bb.eval(); ce_head.eval(); cl_tail_blocks.eval(); cl_tail_norm.eval()
    feats, logits_all, tgts = [], [], []
    for batch in loader:
        imgs, labels = batch[0].to(DEVICE, non_blocking=True), batch[1]
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            fx = forward_frozen_prefix(ce_bb, imgs, grad_from_block)
            ce_tok = ce_bb.norm(forward_blocks_from(fx, ce_bb, grad_from_block))
            ce_cls, _ = split_cls_patches(ce_tok, ce_bb)
            logits = ce_head(ce_cls)
            cl_cls = forward_tail_cls(fx, cl_tail_blocks, cl_tail_norm, ce_bb)
        feats.append(F.normalize(cl_cls.float(), dim=-1).cpu().numpy())
        logits_all.append(logits.float().cpu().numpy())
        tgts.append(np.asarray(labels.cpu() if torch.is_tensor(labels) else labels, dtype=np.int64).reshape(-1))
    if was_b:
        ce_bb.train(); ce_head.train(); cl_tail_blocks.train(); cl_tail_norm.train()
    return (
        np.concatenate(feats, axis=0).astype(np.float32),
        np.concatenate(logits_all, axis=0).astype(np.float32),
        np.concatenate(tgts, axis=0).astype(np.int64),
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("A6000 BaCon Cross-Host Trainer (Plain vs SW-GCD vs NO-PLDA)")
    p.add_argument("--run_name", type=str, required=True)
    p.add_argument("--dataset", type=str, required=True, choices=["aircraft", "scars", "cub", "imagenet_100", "herbarium_19", "cifar100"])
    p.add_argument("--backbone", type=str, default="dinov2_vitb14", choices=["dinov2_vitb14", "dino_vitb16", "dinov2_vitb14_reg"], help="Backbone (dino_vitb16 = official BaCon paper DINOv1, dinov2_vitb14 = DINOv2)")
    p.add_argument("--imb_ratio", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--bb_warmup_epochs", type=int, default=0, help="LP-FT/M1 control: freeze CE+CL backbones for first W epochs")
    p.add_argument("--bb_lr_scale", type=float, default=1.0, help="LP-FT/M1 control: CE+CL backbone LR multiplier after warmup (e.g. 0.2)")
    p.add_argument("--weight_decay", type=float, default=5e-5, help="SGD weight decay (official BaCon bacon.py=5e-5)")
    p.add_argument("--grad_from_block", type=int, default=11)
    # Official BaCon (NeurIPS 2023) parity hyperparameters (previously hardcoded to non-official values)
    p.add_argument("--dist_power", type=float, default=1.1, help="BaCon distribution regularizer power p (official=1.1)")
    p.add_argument("--memax_weight", type=float, default=1.0, help="BaCon distribution regularizer weight (official=1.0)")
    p.add_argument("--cl_warmup", type=int, default=1, help="BaCon ce_warmup epoch to enable soft_con_loss (official=1)")
    p.add_argument("--known_sampling_power", type=float, default=0.8, help="BaCon soft_con known sampling power alpha (official=0.8)")
    p.add_argument("--novel_sampling_power", type=float, default=0.5, help="BaCon soft_con novel sampling power beta (official=0.5)")
    p.add_argument("--logit_adj_strength", type=float, default=0.5, help="BaCon logit adjustment strength tro (official=0.5)")
    p.add_argument("--freq_mode", type=str, default="kmeans", choices=["kmeans", "parametric_hungarian"], help="Frequency estimation mode (official BaCon=kmeans, prototail-kit=parametric_hungarian)")
    p.add_argument("--freq_ema", type=float, default=0.5, help="EMA smoothing for estimated class frequencies (0.0=raw dist_est, 0.5=experiment_bacon.yaml)")
    p.add_argument("--use_ema_teacher", action="store_true", default=False, help="Enable GlobalEMATeacher on CE branch (m0->1.0 cosine, matching BaCon + EMA Teacher)")
    p.add_argument("--teacher_m0", type=float, default=0.996, help="Initial cosine EMA momentum for GlobalEMATeacher")
    p.add_argument("--srd_weight", type=float, default=0.0)
    p.add_argument("--sowf_mode", type=str, default="wiener", choices=["raw", "wiener", "dual_pow", "eb_sat", "w_nuis", "zca_total"])
    p.add_argument("--sowf_beta", type=float, default=0.20)
    p.add_argument("--sowf_refresh", type=int, default=0)
    p.add_argument("--anchor_alpha", type=float, default=0.70)
    p.add_argument("--srd_tau_s", type=float, default=0.15)
    p.add_argument("--srd_tau_t", type=float, default=0.10)
    p.add_argument("--bia_lambda", type=float, default=0.0, help="BIA (ICLR 2026) nuclear-norm regularizer weight on unlabeled CLS tokens (official default 0.004)")
    p.add_argument("--closer_teacher", action="store_true", default=False, help="CloSeR (ECCV 2026) Stage-1 Closed-Set Teacher on D_L + Stage-2 URD")
    p.add_argument("--closer_epochs", type=int, default=20, help="CloSeR Stage-1 closed-set teacher training epochs on D_L")
    p.add_argument("--closer_lr", type=float, default=0.05, help="CloSeR Stage-1 closed-set teacher LR")
    p.add_argument("--adaptive_srd", action="store_true", default=False)
    p.add_argument("--auto_match_tau", action="store_true", default=False)
    p.add_argument("--eval_epochs", type=str, default="", help="Comma-separated 1-based milestone epochs")
    p.add_argument("--dump_milestone_npz", action="store_true", default=False, help="Save compact float16 epXXX_features.npz at every eval milestone")
    p.add_argument("--save_ckpt", action="store_true", default=True, help="Save last.pt, best_du.pt, and best_test.pt")
    p.add_argument("--no_save_ckpt", action="store_true", default=False, help="Disable saving .pt checkpoints")
    p.add_argument("--out_root", type=str, required=True)
    p.add_argument("--overwrite", action="store_true", default=False)
    return p


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.out_root) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "summary.json").is_file() and not args.overwrite:
        print(f"[SKIP DONE] {args.run_name} already completed.", flush=True)
        return
    os.chdir(str(REPO_ROOT))

    s_args = argparse.Namespace(
        dataset_name=args.dataset, imb_ratio=args.imb_ratio, use_ssb_splits=True,
        prop_train_labels=0.5, interpolation=3, crop_pct=0.875, image_size=224, n_views=2,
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
        K, C = len(s_args.train_classes), len(s_args.train_classes) + len(s_args.unlabeled_classes)
        train_dataset, test_dataset, unlabelled_test_ds, datasets = get_datasets(args.dataset, train_tf, test_tf, s_args)
        remap = _DictRemap({int(cls): i for i, cls in enumerate(list(s_args.train_classes) + list(s_args.unlabeled_classes))})
        for ds in (train_dataset.labelled_dataset, train_dataset.unlabelled_dataset, test_dataset, unlabelled_test_ds, datasets["train_labelled"]):
            if ds is not None:
                ds.target_transform = remap
        labelled_test_ds = deepcopy(datasets["train_labelled"])
        labelled_test_ds.transform = test_tf

    label_len = len(train_dataset.labelled_dataset)
    unlabelled_len = len(train_dataset.unlabelled_dataset)
    sw = [1.0 if i < label_len else label_len / unlabelled_len for i in range(len(train_dataset))]
    sampler = torch.utils.data.WeightedRandomSampler(torch.DoubleTensor(sw), num_samples=len(train_dataset))
    pin = DEVICE.type == "cuda"
    nw_eval = min(4, args.num_workers)
    train_loader = DataLoader(
        train_dataset, num_workers=args.num_workers, batch_size=args.batch_size,
        shuffle=False, sampler=sampler, drop_last=True, pin_memory=pin, persistent_workers=(args.num_workers > 0),
    )
    lab_eval_loader = DataLoader(labelled_test_ds, num_workers=nw_eval, batch_size=256, shuffle=False, pin_memory=pin)
    du_eval_loader = DataLoader(unlabelled_test_ds, num_workers=nw_eval, batch_size=256, shuffle=False, pin_memory=pin)
    test_eval_loader = DataLoader(test_dataset, num_workers=nw_eval, batch_size=256, shuffle=False, pin_memory=pin)

    print(
        f"[START BACON] {args.run_name} | {args.dataset} imb={args.imb_ratio} (C={C}, K={K}) | bb={args.backbone} | "
        f"D_L={label_len} D_U={unlabelled_len} Test={len(test_dataset)} | seed={args.seed} ep={args.epochs} bs={args.batch_size} "
        f"| bacon(p={args.dist_power},memax={args.memax_weight},cl_wu={args.cl_warmup},a_k={args.known_sampling_power},a_u={args.novel_sampling_power},wd={args.weight_decay},freq={args.freq_mode}/ema={args.freq_ema},ema_t={args.use_ema_teacher}) "
        f"| srd={args.srd_weight}({args.sowf_mode},a={args.anchor_alpha},R={args.sowf_refresh},tau={args.srd_tau_s}/{args.srd_tau_t},adapt={args.adaptive_srd}) "
        f"| bia={args.bia_lambda} | milestones={eval_milestones}",
        flush=True,
    )

    ce_bb = load_backbone(args.backbone, pretrained=True).to(DEVICE)
    set_finetune_blocks(ce_bb, args.grad_from_block)
    cl_tail_blocks, cl_tail_norm = clone_trainable_tail(ce_bb, args.grad_from_block)
    ce_head = CosineClassifier(768, C, norm_last_layer=True).to(DEVICE)
    cl_head = BaConProjectionHead(
        in_dim=768, out_dim=65536, num_layers=3, hidden_dim=2048, bottleneck_dim=256, use_bn=False, norm_last_layer=True
    ).to(DEVICE)

    # Separate CE and CL optimizers & cosine schedulers (exact official BaCon parity + optional LP-FT/M1 control)
    lpft_on = (int(args.bb_warmup_epochs) > 0) or (float(args.bb_lr_scale) < 1.0)
    if lpft_on:
        w_ep, s_bb, tot_ep = int(args.bb_warmup_epochs), float(args.bb_lr_scale), max(int(args.epochs), 1)
        def _cos(ep: int) -> float:
            return 1e-3 + (1.0 - 1e-3) * 0.5 * (1.0 + math.cos(math.pi * ep / tot_ep))
        ce_bb_g = [{**g, "role": "bb"} for g in get_params_groups(ce_bb)]
        ce_hd_g = [{**g, "role": "head"} for g in get_params_groups(ce_head)]
        optimizer_ce = SGD(ce_bb_g + ce_hd_g, lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
        cl_bb_p = [p for p in cl_tail_blocks.parameters() if p.requires_grad]
        cl_hd_p = [p for p in cl_head.parameters() if p.requires_grad]
        optimizer_cl = SGD(
            [{"params": cl_bb_p, "role": "bb"}, {"params": cl_hd_p, "role": "head"}],
            lr=args.lr, momentum=0.9, weight_decay=args.weight_decay,
        )
        def _make_lmb(opt):
            return [
                (lambda ep, _w=w_ep, _s=s_bb: 0.0 if ep < _w else _s * _cos(ep)) if g.get("role") == "bb"
                else (lambda ep: _cos(ep))
                for g in opt.param_groups
            ]
        scheduler_ce = lr_scheduler.LambdaLR(optimizer_ce, lr_lambda=_make_lmb(optimizer_ce))
        scheduler_cl = lr_scheduler.LambdaLR(optimizer_cl, lr_lambda=_make_lmb(optimizer_cl))
        print(f"[BACON LP-FT/M1] ON (warmup={w_ep} ep, bb_lr_scale={s_bb})", flush=True)
    else:
        ce_module = nn.ModuleList([ce_bb, ce_head])
        cl_trainable_params = [p for p in list(cl_tail_blocks.parameters()) + list(cl_head.parameters()) if p.requires_grad]
        optimizer_ce = SGD(get_params_groups(ce_module), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
        optimizer_cl = SGD(cl_trainable_params, lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
        scheduler_ce = lr_scheduler.CosineAnnealingLR(optimizer_ce, T_max=args.epochs, eta_min=args.lr * 1e-3)
        scheduler_cl = lr_scheduler.CosineAnnealingLR(optimizer_cl, T_max=args.epochs, eta_min=args.lr * 1e-3)

    t_ce_blocks, t_ce_norm, t_ce_head = None, None, None
    if args.use_ema_teacher:
        t_ce_blocks, t_ce_norm, t_ce_head = build_ema_ce_teacher(ce_bb, ce_head, args.grad_from_block, C)
        print(f"[BACON EMA TEACHER] ON (m0={args.teacher_m0} -> 1.0 cosine)", flush=True)

    cluster_criterion = DistillLoss(
        warmup_teacher_temp_epochs=min(30, max(5, args.epochs // 3)),
        nepochs=args.epochs, ncrops=2, warmup_teacher_temp=0.07, teacher_temp=0.04,
    )
    sup_con_crit = SupConLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    def _estimate_freqs(xl, ll, yl, xu, lu, seed_val: int) -> torch.Tensor:
        if args.freq_mode == "parametric_hungarian":
            return estimate_bacon_freqs_parametric(ll, yl, lu, C, K, device=DEVICE)
        return estimate_bacon_freqs_gpu(xl, yl, xu, C, K, seed=seed_val, device=DEVICE)

    xl0, ll0, yl0 = extract_bacon_feats_and_logits(ce_bb, ce_head, cl_tail_blocks, cl_tail_norm, lab_eval_loader, args.grad_from_block)
    xu0, lu0, _ = extract_bacon_feats_and_logits(ce_bb, ce_head, cl_tail_blocks, cl_tail_norm, du_eval_loader, args.grad_from_block)
    est_freqs = _estimate_freqs(xl0, ll0, yl0, xu0, lu0, seed_val=args.seed)
    logit_adj = distribution_logit_adjustment(est_freqs, strength=args.logit_adj_strength)

    use_srd = (args.srd_weight > 0.0) and (not args.closer_teacher)
    use_closer = bool(args.closer_teacher) and (args.srd_weight > 0.0)
    eff_srd_weight = float(args.srd_weight)
    eff_tau_t = float(args.srd_tau_t)
    sowf_buf, ep0_blocks, ep0_norm, ref_blocks, ref_norm = None, None, None, None, None
    closer_blocks, closer_norm, closer_protos = None, None, None
    if use_closer:
        print(f"[BACON CloSeR] Training Stage-1 Closed-Set Teacher on D_L ({len(train_dataset.labelled_dataset)} imgs, K={K}, ep={args.closer_epochs})...", flush=True)
        closer_blocks, closer_norm, closer_protos = train_closed_set_teacher(
            ce_bb, train_dataset.labelled_dataset, K, args.grad_from_block,
            epochs=args.closer_epochs, lr=args.closer_lr, batch_size=args.batch_size,
            num_workers=min(2, args.num_workers), device=DEVICE,
        )
    elif use_srd:
        sowf_buf = OnlineSOWFBuffer(dim=768, mode=args.sowf_mode, shrinkage="oas", dual_beta=args.sowf_beta).to(DEVICE)
        ep0_blocks, ep0_norm = snapshot_tail(cl_tail_blocks, cl_tail_norm)
        ref_blocks, ref_norm = snapshot_tail(cl_tail_blocks, cl_tail_norm)
        st0 = sowf_buf.refresh(xl0, yl0, xu0, is_epoch0=True)
        if args.adaptive_srd:
            eff_srd_weight = float(args.srd_weight) * ((1.0 - float(st0.get("rho_w", 0.0))) ** 2)
        if args.auto_match_tau and args.sowf_mode == "raw":
            eff_tau_t, ratio = _compute_scale_matched_tau(xl0, yl0, xu0, args.srd_tau_t, dual_beta=args.sowf_beta, seed=args.seed)
            print(f"[AUTO-TAU] raw/sowf std ratio={ratio:.3f} -> eff_tau_t={eff_tau_t:.4f}", flush=True)
        print(f"[BACON SOWF ep0] mode={args.sowf_mode} rho_w={st0.get('rho_w', 0.0):.3f} eff_w={eff_srd_weight:.3f} eff_tau_t={eff_tau_t:.3f}", flush=True)

    seed_everything(args.seed + 1000)
    t0 = time.time()
    sup_w = 0.35
    cl_warmup = int(args.cl_warmup)
    milestone_rows: List[Dict] = []
    do_save_ckpt = bool(args.save_ckpt and not args.no_save_ckpt)
    best_du_score, best_du_epoch = -1.0, -1
    best_test_score, best_test_epoch = -1.0, -1

    for epoch in range(args.epochs):
        t_ep = time.time()
        if epoch > 0 and epoch % 10 == 0:
            xl_e, ll_e, yl_e = extract_bacon_feats_and_logits(ce_bb, ce_head, cl_tail_blocks, cl_tail_norm, lab_eval_loader, args.grad_from_block)
            xu_e, lu_e, _ = extract_bacon_feats_and_logits(ce_bb, ce_head, cl_tail_blocks, cl_tail_norm, du_eval_loader, args.grad_from_block)
            raw_freqs = _estimate_freqs(xl_e, ll_e, yl_e, xu_e, lu_e, seed_val=args.seed + epoch)
            if args.freq_ema > 0.0:
                est_freqs = float(args.freq_ema) * est_freqs + (1.0 - float(args.freq_ema)) * raw_freqs
            else:
                est_freqs = raw_freqs
            logit_adj = distribution_logit_adjustment(est_freqs, strength=args.logit_adj_strength)
            if use_srd and args.sowf_refresh > 0 and (epoch % args.sowf_refresh == 0):
                st_e = sowf_buf.refresh(xl_e, yl_e, xu_e, is_epoch0=False)
                ref_blocks, ref_norm = snapshot_tail(cl_tail_blocks, cl_tail_norm)
                print(f"[BACON SOWF refresh ep{epoch}] mode={args.sowf_mode} rho_w={st_e.get('rho_w', 0.0):.3f}", flush=True)

        ce_bb.train(); ce_head.train(); cl_tail_blocks.train(); cl_head.train(); cl_tail_norm.eval()
        teacher_m = 1.0 - (1.0 - float(args.teacher_m0)) * 0.5 * (1.0 + math.cos(math.pi * epoch / max(args.epochs, 1)))
        m_tot, m_ce, m_cl, m_srd, n_st = 0.0, 0.0, 0.0, 0.0, 0
        for batch in train_loader:
            images, class_labels, _, mask_lab = batch
            mask_lab = mask_lab[:, 0].to(DEVICE, non_blocking=True).bool()
            class_labels = class_labels.to(DEVICE, non_blocking=True)
            images = torch.cat(images, dim=0).to(DEVICE, non_blocking=True)

            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                    frozen_x = forward_frozen_prefix(ce_bb, images, args.grad_from_block)
                    if use_srd:
                        r_cls = forward_tail_cls(frozen_x, ref_blocks, ref_norm, ce_bb).float()
                        e0_cls = forward_tail_cls(frozen_x, ep0_blocks, ep0_norm, ce_bb).float()
                    elif use_closer:
                        r_cls = forward_tail_cls(frozen_x, closer_blocks, closer_norm, ce_bb).float()
                        e0_cls = None
                    else:
                        r_cls, e0_cls = None, None
                    if args.use_ema_teacher:
                        t_cls = forward_tail_cls(frozen_x, t_ce_blocks, t_ce_norm, ce_bb)
                        teacher_logits = t_ce_head(t_cls).float()
                    else:
                        teacher_logits = None
            del images

            # Stage 1: CE branch (separate optimizer_ce, exact BaCon parity)
            optimizer_ce.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                ce_tok = ce_bb.norm(forward_blocks_from(frozen_x, ce_bb, args.grad_from_block))
                ce_cls, _ = split_cls_patches(ce_tok, ce_bb)
                class_logits = ce_head(ce_cls)
            logits_f = class_logits.float()
            sup_logits = torch.cat([f[mask_lab] for f in (logits_f / 0.1).chunk(2)], dim=0)
            cls_loss = F.cross_entropy(sup_logits, class_labels[mask_lab].repeat(2))
            t_out = teacher_logits if teacher_logits is not None else logits_f.detach()
            distill_loss = cluster_criterion(logits_f, t_out, epoch)
            dist_reg = distribution_regularizer(logits_f, est_freqs, temperature=0.1, power=args.dist_power)
            ce_obj = (1.0 - sup_w) * (distill_loss + float(args.memax_weight) * dist_reg) + sup_w * cls_loss
            if use_srd:
                srd_ce = spectral_relational_distill_loss(
                    ce_cls.float(), z_ref=r_cls, sowf_buf=sowf_buf, z_ep0=e0_cls,
                    n_views=2, tau_student=args.srd_tau_s, tau_teacher=eff_tau_t,
                    anchor_alpha=args.anchor_alpha, cross_view=True,
                )
                ce_total = ce_obj + 0.5 * eff_srd_weight * srd_ce
                srd_ce_val = float(srd_ce.item())
            elif use_closer:
                srd_ce = closer_urd_loss(
                    ce_cls.float(), z_teacher=r_cls, teacher_protos=closer_protos,
                    n_views=2, tau_student=args.srd_tau_s, tau_teacher=eff_tau_t, global_weight=0.5,
                )
                ce_total = ce_obj + 0.5 * eff_srd_weight * srd_ce
                srd_ce_val = float(srd_ce.item())
            else:
                ce_total = ce_obj
                srd_ce_val = 0.0
            if args.bia_lambda > 0.0:
                u_mask = ~mask_lab
                if int(u_mask.sum().item()) >= 2:
                    z1_n, z2_n = F.normalize(ce_cls.float(), dim=-1).chunk(2, dim=0)
                    bia_ce = -0.5 * (
                        torch.linalg.svdvals(z1_n[u_mask]).sum()
                        + torch.linalg.svdvals(z2_n[u_mask]).sum()
                    )
                    ce_total = ce_total + 0.5 * float(args.bia_lambda) * bia_ce
            ce_val = float(ce_obj.item())
            logits_det = logits_f.detach()
            scaler.scale(ce_total).backward()
            if lpft_on and (epoch < int(args.bb_warmup_epochs) or float(args.bb_lr_scale) <= 0.0):
                for g in optimizer_ce.param_groups:
                    if g.get("role") == "bb":
                        for p in g["params"]:
                            p.grad = None
            scaler.step(optimizer_ce)

            # Stage 2: CL branch (separate optimizer_cl, exact BaCon parity)
            optimizer_cl.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                cl_cls = forward_tail_cls_grad(frozen_x, cl_tail_blocks, cl_tail_norm, ce_bb)
                cl_proj = cl_head(cl_cls)
            cl_proj_f = F.normalize(cl_proj.float(), dim=-1)
            con_logits, con_labels = info_nce_logits(features=cl_proj_f, device=DEVICE)
            unsup_con = F.cross_entropy(con_logits, con_labels)
            sup_proj = torch.cat([f[mask_lab].unsqueeze(1) for f in cl_proj_f.chunk(2)], dim=1)
            sup_con = sup_con_crit(sup_proj, labels=class_labels[mask_lab])
            if epoch >= cl_warmup:
                soft_con = soft_pseudo_label_contrastive_loss(
                    logits=logits_det, contrastive_features=cl_proj_f,
                    labeled_targets=class_labels, labeled_mask=mask_lab,
                    estimated_frequencies=est_freqs, logit_adjustment=logit_adj,
                    num_views=2, temperature=0.1,
                    known_sampling_power=args.known_sampling_power,
                    novel_sampling_power=args.novel_sampling_power,
                )
                cl_obj = (1.0 - sup_w) * unsup_con + 0.5 * sup_w * sup_con + 0.5 * sup_w * soft_con
            else:
                cl_obj = (1.0 - sup_w) * unsup_con + sup_w * sup_con
            if use_srd:
                srd_cl = spectral_relational_distill_loss(
                    cl_cls.float(), z_ref=r_cls, sowf_buf=sowf_buf, z_ep0=e0_cls,
                    n_views=2, tau_student=args.srd_tau_s, tau_teacher=eff_tau_t,
                    anchor_alpha=args.anchor_alpha, cross_view=True,
                )
                cl_total = cl_obj + 0.5 * eff_srd_weight * srd_cl
                srd_cl_val = float(srd_cl.item())
            elif use_closer:
                srd_cl = closer_urd_loss(
                    cl_cls.float(), z_teacher=r_cls, teacher_protos=closer_protos,
                    n_views=2, tau_student=args.srd_tau_s, tau_teacher=eff_tau_t, global_weight=0.5,
                )
                cl_total = cl_obj + 0.5 * eff_srd_weight * srd_cl
                srd_cl_val = float(srd_cl.item())
            else:
                cl_total = cl_obj
                srd_cl_val = 0.0
            if args.bia_lambda > 0.0:
                u_mask = ~mask_lab
                if int(u_mask.sum().item()) >= 2:
                    z1_n, z2_n = F.normalize(cl_cls.float(), dim=-1).chunk(2, dim=0)
                    bia_cl = -0.5 * (
                        torch.linalg.svdvals(z1_n[u_mask]).sum()
                        + torch.linalg.svdvals(z2_n[u_mask]).sum()
                    )
                    cl_total = cl_total + 0.5 * float(args.bia_lambda) * bia_cl
            cl_val = float(cl_obj.item())
            scaler.scale(cl_total).backward()
            if lpft_on and (epoch < int(args.bb_warmup_epochs) or float(args.bb_lr_scale) <= 0.0):
                for g in optimizer_cl.param_groups:
                    if g.get("role") == "bb":
                        for p in g["params"]:
                            p.grad = None
            scaler.step(optimizer_cl)
            scaler.update()

            if args.use_ema_teacher:
                ema_update_ce_teacher(t_ce_blocks, t_ce_head, ce_bb, ce_head, args.grad_from_block, teacher_m)

            srd_val = 0.5 * (srd_ce_val + srd_cl_val)
            m_tot += ce_val + cl_val + (eff_srd_weight * srd_val if (use_srd or use_closer) else 0.0)
            m_ce += ce_val; m_cl += cl_val; m_srd += srd_val; n_st += 1

        scheduler_ce.step()
        scheduler_cl.step()
        ep1 = epoch + 1
        if ep1 in (1, 5) or ep1 % 10 == 0 or ep1 in eval_milestones:
            vram = torch.cuda.max_memory_allocated() / (1024 ** 2) if DEVICE.type == "cuda" else 0.0
            print(
                f"  ep {ep1:03d}/{args.epochs:03d} | loss={m_tot/n_st:.3f} (ce={m_ce/n_st:.3f} cl={m_cl/n_st:.3f} srd={m_srd/n_st:.3f}) "
                f"| {time.time()-t_ep:.1f}s | peakVRAM={vram:.0f}MB",
                flush=True,
            )

        if ep1 in eval_milestones:
            xl_f, _, yl_f = extract_bacon_feats_and_logits(ce_bb, ce_head, cl_tail_blocks, cl_tail_norm, lab_eval_loader, args.grad_from_block)
            xu_f, lu_f, yu_f = extract_bacon_feats_and_logits(ce_bb, ce_head, cl_tail_blocks, cl_tail_norm, du_eval_loader, args.grad_from_block)
            xt_f, lt_f, yt_f = extract_bacon_feats_and_logits(ce_bb, ce_head, cl_tail_blocks, cl_tail_norm, test_eval_loader, args.grad_from_block)
            ev = eval_locked_3seed(xl_f, yl_f, xu_f, yu_f, xt_f, yt_f, C=C, K=K, logits_du=lu_f, logits_test=lt_f, seeds=(0, 1, 2))
            row = {
                "run_name": args.run_name, "dataset": args.dataset, "seed": args.seed, "epoch": ep1,
                "sowf_mode": args.sowf_mode, "val_frac": 0.0,
                "eff_srd_w": round(eff_srd_weight, 3), "eff_tau_t": round(eff_tau_t, 4), **ev,
            }
            milestone_rows.append(row)
            print(
                f"  [MILESTONE ep={ep1:03d}] HEAD={ev['head_te_mac']:5.2f} | "
                f"TE RAW+KM={ev['raw_te_km']:5.2f}(uF={ev['raw_te_km_ufew']:4.1f}) "
                f"RAW+CW={ev['raw_te_cw']:5.2f} PLDA+CW={ev['plda_te_cw']:5.2f} H50+CW={ev['hyb50_te_cw']:5.2f} | "
                f"Orc={ev['raw_te_orc']:4.1f} 10NN={ev['raw_te_10nn']:4.1f} | "
                f"DU R_CW={ev['raw_du_cw_mac']:4.1f} P_CW={ev['plda_du_cw_mac']:4.1f}",
                flush=True,
            )
            with open(out_dir / "epoch_curve.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(milestone_rows[0].keys()))
                w.writeheader()
                w.writerows(milestone_rows)
            if do_save_ckpt:
                base_ckpt = {
                    "host": "BaCon",
                    "epoch": ep1,
                    "ce_bb": ce_bb.state_dict(),
                    "ce_head": ce_head.state_dict(),
                    "cl_tail_blocks": cl_tail_blocks.state_dict(),
                    "cl_tail_norm": cl_tail_norm.state_dict(),
                    "cl_head": cl_head.state_dict(),
                    "sowf_buf": sowf_buf.state_dict() if sowf_buf is not None else None,
                    "num_known": K,
                    "num_classes": C,
                    "metrics": ev,
                    "args": vars(args),
                }
                torch.save({
                    **base_ckpt,
                    "optimizer_ce": optimizer_ce.state_dict(),
                    "optimizer_cl": optimizer_cl.state_dict(),
                    "scheduler_ce": scheduler_ce.state_dict(),
                    "scheduler_cl": scheduler_cl.state_dict(),
                }, out_dir / "last.pt")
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
                np.savez_compressed(
                    out_dir / "final_features.npz",
                    x_lab=xl_f, y_lab=yl_f, x_du=xu_f, y_du=yu_f, logits_du=lu_f,
                    x_test=xt_f, y_test=yt_f, logits_test=lt_f, num_known=np.int64(K), num_classes=np.int64(C),
                )
                summary = {
                    "host": "BaCon", "run_name": args.run_name, "dataset": args.dataset, "imb_ratio": args.imb_ratio,
                    "seed": args.seed, "epochs": args.epochs, "sowf_mode": args.sowf_mode,
                    "srd_weight": args.srd_weight, "eff_srd_weight": eff_srd_weight,
                    "anchor_alpha": args.anchor_alpha, "srd_tau_s": args.srd_tau_s, "eff_tau_t": eff_tau_t,
                    "bia_lambda": args.bia_lambda,
                    "bacon_cfg": {
                        "dist_power": args.dist_power, "memax_weight": args.memax_weight,
                        "cl_warmup": args.cl_warmup, "known_sampling_power": args.known_sampling_power,
                        "novel_sampling_power": args.novel_sampling_power, "logit_adj_strength": args.logit_adj_strength,
                        "weight_decay": args.weight_decay, "freq_mode": args.freq_mode, "freq_ema": args.freq_ema,
                        "use_ema_teacher": args.use_ema_teacher, "teacher_m0": args.teacher_m0,
                    },
                    "train_sec": round(time.time() - t0, 1),
                    "best_du_epoch": best_du_epoch, "best_du_score": round(best_du_score, 4),
                    "best_test_epoch": best_test_epoch, "best_test_score": round(best_test_score, 4),
                    "final_metrics": ev, "milestones": milestone_rows,
                }
                (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
                print(f"[DONE] {args.run_name} saved to {out_dir} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
