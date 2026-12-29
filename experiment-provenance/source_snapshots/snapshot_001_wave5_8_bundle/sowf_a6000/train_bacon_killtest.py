"""Self-contained Linux/A6000 Cross-Host Trainer: BaCon (NeurIPS 2023) + SW-GCD vs NO-PLDA Controls.

Supports all 6 LT-GCD benchmarks: imagenet_100, cifar100, herbarium_19, aircraft, scars, cub.
Saves exact same epoch_curve.csv / final_features.npz / summary.json schema as train_simgcd_killtest.py
so summarize_a6000.py aggregates SimGCD and BaCon side-by-side automatically.
"""
from __future__ import annotations

import argparse
import csv
import json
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
    soft_pseudo_label_contrastive_loss,
)
from sowf_a6000.eval_suite import eval_locked_3seed
from sowf_a6000.swgt_losses import OnlineSOWFBuffer, spectral_relational_distill_loss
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
    for m in (tail_blocks, tail_norm):
        m.train()
        for p in m.parameters():
            p.requires_grad = True
    return tail_blocks, tail_norm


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
    p.add_argument("--imb_ratio", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--grad_from_block", type=int, default=11)
    p.add_argument("--srd_weight", type=float, default=0.0)
    p.add_argument("--sowf_mode", type=str, default="wiener", choices=["raw", "wiener", "dual_pow", "eb_sat"])
    p.add_argument("--sowf_beta", type=float, default=0.20)
    p.add_argument("--sowf_refresh", type=int, default=0)
    p.add_argument("--anchor_alpha", type=float, default=0.70)
    p.add_argument("--srd_tau_s", type=float, default=0.15)
    p.add_argument("--srd_tau_t", type=float, default=0.10)
    p.add_argument("--adaptive_srd", action="store_true", default=False)
    p.add_argument("--auto_match_tau", action="store_true", default=False)
    p.add_argument("--eval_epochs", type=str, default="", help="Comma-separated 1-based milestone epochs")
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
        f"[START BACON] {args.run_name} | {args.dataset} imb={args.imb_ratio} (C={C}, K={K}) | "
        f"D_L={label_len} D_U={unlabelled_len} Test={len(test_dataset)} | seed={args.seed} ep={args.epochs} "
        f"| srd={args.srd_weight}({args.sowf_mode},a={args.anchor_alpha},R={args.sowf_refresh},tau={args.srd_tau_s}/{args.srd_tau_t},adapt={args.adaptive_srd}) "
        f"| milestones={eval_milestones}",
        flush=True,
    )

    ce_bb = load_backbone("dinov2_vitb14", pretrained=True).to(DEVICE)
    set_finetune_blocks(ce_bb, args.grad_from_block)
    cl_tail_blocks, cl_tail_norm = clone_trainable_tail(ce_bb, args.grad_from_block)
    ce_head = CosineClassifier(768, C, norm_last_layer=True).to(DEVICE)
    cl_head = BaConProjectionHead(
        in_dim=768, out_dim=65536, num_layers=3, hidden_dim=2048, bottleneck_dim=256, use_bn=False, norm_last_layer=True
    ).to(DEVICE)
    wrapper = nn.ModuleList([ce_bb, ce_head, cl_tail_blocks, cl_tail_norm, cl_head])

    optimizer = SGD(get_params_groups(wrapper), lr=args.lr, momentum=0.9, weight_decay=5e-5)
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 1e-3)
    cluster_criterion = DistillLoss(
        warmup_teacher_temp_epochs=min(30, max(5, args.epochs // 3)),
        nepochs=args.epochs, ncrops=2, warmup_teacher_temp=0.07, teacher_temp=0.04,
    )
    sup_con_crit = SupConLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    xl0, _, yl0 = extract_bacon_feats_and_logits(ce_bb, ce_head, cl_tail_blocks, cl_tail_norm, lab_eval_loader, args.grad_from_block)
    xu0, _, _ = extract_bacon_feats_and_logits(ce_bb, ce_head, cl_tail_blocks, cl_tail_norm, du_eval_loader, args.grad_from_block)
    est_freqs = estimate_bacon_freqs_gpu(xl0, yl0, xu0, C, K, seed=args.seed, device=DEVICE)
    logit_adj = distribution_logit_adjustment(est_freqs, strength=0.5)

    use_srd = args.srd_weight > 0.0
    eff_srd_weight = float(args.srd_weight)
    eff_tau_t = float(args.srd_tau_t)
    sowf_buf, ep0_blocks, ep0_norm, ref_blocks, ref_norm = None, None, None, None, None
    if use_srd:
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
    cl_warmup = min(30, max(5, args.epochs // 3))
    milestone_rows: List[Dict] = []

    for epoch in range(args.epochs):
        t_ep = time.time()
        if epoch > 0 and epoch % 10 == 0:
            xl_e, _, yl_e = extract_bacon_feats_and_logits(ce_bb, ce_head, cl_tail_blocks, cl_tail_norm, lab_eval_loader, args.grad_from_block)
            xu_e, _, _ = extract_bacon_feats_and_logits(ce_bb, ce_head, cl_tail_blocks, cl_tail_norm, du_eval_loader, args.grad_from_block)
            est_freqs = estimate_bacon_freqs_gpu(xl_e, yl_e, xu_e, C, K, seed=args.seed + epoch, device=DEVICE)
            logit_adj = distribution_logit_adjustment(est_freqs, strength=0.5)
            if use_srd and args.sowf_refresh > 0 and (epoch % args.sowf_refresh == 0):
                st_e = sowf_buf.refresh(xl_e, yl_e, xu_e, is_epoch0=False)
                ref_blocks, ref_norm = snapshot_tail(cl_tail_blocks, cl_tail_norm)
                print(f"[BACON SOWF refresh ep{epoch}] mode={args.sowf_mode} rho_w={st_e.get('rho_w', 0.0):.3f}", flush=True)

        wrapper.train()
        m_tot, m_ce, m_cl, m_srd, n_st = 0.0, 0.0, 0.0, 0.0, 0
        for batch in train_loader:
            images, class_labels, _, mask_lab = batch
            mask_lab = mask_lab[:, 0].to(DEVICE, non_blocking=True).bool()
            class_labels = class_labels.to(DEVICE, non_blocking=True)
            images = torch.cat(images, dim=0).to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                    frozen_x = forward_frozen_prefix(ce_bb, images, args.grad_from_block)
                    if use_srd:
                        r_cls = forward_tail_cls(frozen_x, ref_blocks, ref_norm, ce_bb).float()
                        e0_cls = forward_tail_cls(frozen_x, ep0_blocks, ep0_norm, ce_bb).float()
                    else:
                        r_cls, e0_cls = None, None
            del images

            # Stage 1: CE branch
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                ce_tok = ce_bb.norm(forward_blocks_from(frozen_x, ce_bb, args.grad_from_block))
                ce_cls, _ = split_cls_patches(ce_tok, ce_bb)
                class_logits = ce_head(ce_cls)
            logits_f = class_logits.float()
            sup_logits = torch.cat([f[mask_lab] for f in (logits_f / 0.1).chunk(2)], dim=0)
            cls_loss = F.cross_entropy(sup_logits, class_labels[mask_lab].repeat(2))
            distill_loss = cluster_criterion(logits_f, logits_f.detach(), epoch)
            dist_reg = distribution_regularizer(logits_f, est_freqs, temperature=0.1, power=0.65)
            ce_obj = (1.0 - sup_w) * (distill_loss + 2.0 * dist_reg) + sup_w * cls_loss
            if use_srd:
                srd_ce = spectral_relational_distill_loss(
                    ce_cls.float(), z_ref=r_cls, sowf_buf=sowf_buf, z_ep0=e0_cls,
                    n_views=2, tau_student=args.srd_tau_s, tau_teacher=eff_tau_t,
                    anchor_alpha=args.anchor_alpha, cross_view=True,
                )
                ce_total = ce_obj + 0.5 * eff_srd_weight * srd_ce
                srd_ce_val = float(srd_ce.item())
            else:
                ce_total = ce_obj
                srd_ce_val = 0.0
            ce_val = float(ce_obj.item())
            logits_det = logits_f.detach()
            scaler.scale(ce_total).backward()

            # Stage 2: CL branch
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
                    num_views=2, temperature=0.1, known_sampling_power=0.5, novel_sampling_power=0.5,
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
            else:
                cl_total = cl_obj
                srd_cl_val = 0.0
            cl_val = float(cl_obj.item())
            scaler.scale(cl_total).backward()

            scaler.step(optimizer)
            scaler.update()

            srd_val = 0.5 * (srd_ce_val + srd_cl_val)
            m_tot += ce_val + cl_val + (eff_srd_weight * srd_val if use_srd else 0.0)
            m_ce += ce_val; m_cl += cl_val; m_srd += srd_val; n_st += 1

        scheduler.step()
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
                    "train_sec": round(time.time() - t0, 1),
                    "final_metrics": ev, "milestones": milestone_rows,
                }
                (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
                print(f"[DONE] {args.run_name} saved to {out_dir} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
