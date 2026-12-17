"""Linux/A6000 Multi-Epoch Kill-Test & 200-Epoch Validation Trainer (SimGCD + Online PLDA vs NO-PLDA Controls).

Strictly zero-leakage & zero test-based checkpoint selection:
- Supports --eval_epochs "15,30,60,100,200" to log intermediate milestones (HEAD, RAW+KM, PLDA+CapW, Hyb50+CapW,
  Oracle, 10-NN, D_U) into epoch_curve.csv AND saves final_features.npz + summary.json at FINAL epoch.
- Supports --sowf_mode {raw, wiener, dual_pow, eb_sat} so NO-PLDA controls (T=I) run through the exact same code!
- Runs directly from repo root (Alo_SimGCD worktree); zero hardcoded Windows paths.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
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
from model import ContrastiveLearningViewGenerator, DINOHead, DistillLoss, SupConLoss, get_params_groups, info_nce_logits
from sowf_a6000.eval_suite import eval_locked_3seed
from sowf_a6000.swgt_losses import OnlineSOWFBuffer, spectral_relational_distill_loss


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class _DictRemap:
    def __init__(self, mapping: Dict[int, int]) -> None:
        self.mapping = dict(mapping)

    def __call__(self, x: int) -> int:
        return self.mapping[int(x)]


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
    p = argparse.ArgumentParser("A6000 SimGCD Multi-Epoch Kill-Test & 200-ep Trainer")
    p.add_argument("--run_name", type=str, required=True)
    p.add_argument("--dataset", type=str, required=True, choices=["aircraft", "scars", "cub", "imagenet_100", "herbarium_19"])
    p.add_argument("--imb_ratio", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--grad_from_block", type=int, default=11)
    p.add_argument("--srd_weight", type=float, default=0.0)
    p.add_argument("--sowf_mode", type=str, default="dual_pow", choices=["raw", "wiener", "dual_pow", "eb_sat"])
    p.add_argument("--sowf_beta", type=float, default=0.20)
    p.add_argument("--sowf_refresh", type=int, default=10)
    p.add_argument("--anchor_alpha", type=float, default=0.35)
    p.add_argument("--srd_tau_s", type=float, default=0.15)
    p.add_argument("--srd_tau_t", type=float, default=0.10)
    p.add_argument("--adaptive_srd", action="store_true", default=False)
    p.add_argument("--eval_epochs", type=str, default="", help="Comma-separated 1-based epochs to log milestones (e.g. '15,30,60,100,200')")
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
    s_args = get_class_splits(s_args)
    K = len(s_args.train_classes)
    C = K + len(s_args.unlabeled_classes)
    eval_milestones = sorted(set(int(x.strip()) for x in args.eval_epochs.split(",") if x.strip()))
    if args.epochs not in eval_milestones:
        eval_milestones.append(args.epochs)

    seed_everything(args.seed)
    if DEVICE.type == "cuda":
        torch.backends.cudnn.benchmark = True

    train_tf, test_tf = get_transform("imagenet", image_size=224, args=s_args)
    train_tf = ContrastiveLearningViewGenerator(base_transform=train_tf, n_views=2)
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
    train_loader = DataLoader(
        train_dataset, num_workers=args.num_workers, batch_size=args.batch_size,
        shuffle=False, sampler=sampler, drop_last=True, pin_memory=pin, persistent_workers=(args.num_workers > 0),
    )
    lab_eval_loader = DataLoader(labelled_test_ds, num_workers=min(4, args.num_workers), batch_size=256, shuffle=False, pin_memory=pin)
    du_eval_loader = DataLoader(unlabelled_test_ds, num_workers=min(4, args.num_workers), batch_size=256, shuffle=False, pin_memory=pin)
    test_eval_loader = DataLoader(test_dataset, num_workers=min(4, args.num_workers), batch_size=256, shuffle=False, pin_memory=pin)

    print(
        f"[START A6000] {args.run_name} | {args.dataset} imb={args.imb_ratio} (C={C}, K={K}) | "
        f"D_L={label_len} D_U={unlabelled_len} Test={len(test_dataset)} | seed={args.seed} ep={args.epochs} "
        f"| srd={args.srd_weight}({args.sowf_mode},a={args.anchor_alpha},R={args.sowf_refresh},tau={args.srd_tau_s}/{args.srd_tau_t},adapt={args.adaptive_srd}) "
        f"| milestones={eval_milestones}",
        flush=True,
    )

    backbone = load_backbone("dinov2_vitb14", pretrained=True).to(DEVICE)
    set_finetune_blocks(backbone, args.grad_from_block)
    projector = DINOHead(in_dim=768, out_dim=C, nlayers=3).to(DEVICE)
    student = nn.Sequential(backbone, projector).to(DEVICE)

    optimizer = SGD(get_params_groups(student), lr=args.lr, momentum=0.9, weight_decay=5e-5)
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 1e-3)
    cluster_criterion = DistillLoss(
        warmup_teacher_temp_epochs=min(30, max(5, args.epochs // 3)),
        nepochs=args.epochs, ncrops=2, warmup_teacher_temp=0.07, teacher_temp=0.04,
    )
    sup_con_crit = SupConLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    use_srd = args.srd_weight > 0.0
    eff_srd_weight = float(args.srd_weight)
    sowf_buf, ep0_blocks, ep0_norm, ref_blocks, ref_norm = None, None, None, None, None
    if use_srd:
        sowf_buf = OnlineSOWFBuffer(dim=768, mode=args.sowf_mode, shrinkage="oas", dual_beta=args.sowf_beta).to(DEVICE)
        ep0_blocks, ep0_norm = clone_tail_blocks(backbone, args.grad_from_block)
        ref_blocks, ref_norm = clone_tail_blocks(backbone, args.grad_from_block)
        xl0, _, yl0 = extract_features_and_logits(backbone, projector, lab_eval_loader)
        xu0, _, _ = extract_features_and_logits(backbone, projector, du_eval_loader)
        st0 = sowf_buf.refresh(xl0, yl0, xu0, is_epoch0=True)
        if args.adaptive_srd:
            eff_srd_weight = float(args.srd_weight) * ((1.0 - float(st0.get("rho_w", 0.0))) ** 2)
        print(f"[SOWF ep0] mode={args.sowf_mode} rho_w={st0.get('rho_w', 0.0):.3f} eff_w={eff_srd_weight:.3f}", flush=True)

    seed_everything(args.seed + 1000)
    t0 = time.time()
    milestone_rows: List[Dict] = []

    for epoch in range(args.epochs):
        t_ep = time.time()
        if use_srd and epoch > 0 and args.sowf_refresh > 0 and (epoch % args.sowf_refresh == 0):
            xl_e, _, yl_e = extract_features_and_logits(backbone, projector, lab_eval_loader)
            xu_e, _, _ = extract_features_and_logits(backbone, projector, du_eval_loader)
            st_e = sowf_buf.refresh(xl_e, yl_e, xu_e, is_epoch0=False)
            ref_blocks, ref_norm = clone_tail_blocks(backbone, args.grad_from_block)
            print(f"[SOWF refresh ep{epoch}] mode={args.sowf_mode} rho_w={st_e.get('rho_w', 0.0):.3f}", flush=True)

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
                    n_views=2, tau_student=args.srd_tau_s, tau_teacher=args.srd_tau_t,
                    anchor_alpha=args.anchor_alpha, cross_view=True,
                )
                loss = loss + eff_srd_weight * srd_loss
            else:
                srd_loss = loss.new_tensor(0.0)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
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
            ev = eval_locked_3seed(xl_f, yl_f, xu_f, yu_f, xt_f, yt_f, C=C, K=K, logits_du=lu_f, logits_test=lt_f, seeds=(0, 1, 2))
            row = {"run_name": args.run_name, "dataset": args.dataset, "seed": args.seed, "epoch": ep1, "sowf_mode": args.sowf_mode, "eff_srd_w": round(eff_srd_weight, 3), **ev}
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
            if ep1 == args.epochs:
                np.savez_compressed(
                    out_dir / "final_features.npz",
                    x_lab=xl_f, y_lab=yl_f, x_du=xu_f, y_du=yu_f, logits_du=lu_f,
                    x_test=xt_f, y_test=yt_f, logits_test=lt_f, num_known=np.int64(K), num_classes=np.int64(C),
                )
                summary = {
                    "run_name": args.run_name, "dataset": args.dataset, "imb_ratio": args.imb_ratio,
                    "seed": args.seed, "epochs": args.epochs, "sowf_mode": args.sowf_mode,
                    "srd_weight": args.srd_weight, "eff_srd_weight": eff_srd_weight,
                    "anchor_alpha": args.anchor_alpha, "srd_tau_s": args.srd_tau_s, "srd_tau_t": args.srd_tau_t,
                    "train_sec": round(time.time() - t0, 1),
                    "final_metrics": ev, "milestones": milestone_rows,
                }
                (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
                print(f"[DONE] {args.run_name} saved to {out_dir} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
