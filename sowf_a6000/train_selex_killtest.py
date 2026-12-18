"""Self-contained Linux/Colab/A6000 Cross-Host Trainer #3: Alo_SelEx (ECCV 2024) + SW-GCD vs NO-PLDA.

Supports all 6 LT-GCD benchmarks: cifar100, imagenet_100, herbarium_19, aircraft, scars, cub.
Implements exact SelEx hierarchical multi-level SSKM (C, C/2, C/4) + confusion-weighted
LabelSmoothing InfoNCE + multi-level sub-dimension SupConLoss on DINOv2 ViT-B/14.
Saves exact same epoch_curve.csv / final_features.npz / summary.json schema as
train_simgcd_killtest.py and train_bacon_killtest.py for direct eval_full_mmf.py compatibility.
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
from model import ContrastiveLearningViewGenerator, DINOHead, SupConLoss, get_params_groups
from sowf_a6000.eval_suite import eval_locked_3seed, run_greedy_kmeans_gpu, run_sskm_gpu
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


def selex_info_nce_label_smoothing(
    features: torch.Tensor,
    confusion_factor: torch.Tensor,
    temperature: float = 1.0,
    smoothing: float = 0.5,
) -> torch.Tensor:
    """Exact SelEx confusion-weighted label-smoothed InfoNCE."""
    f = F.normalize(features, dim=-1)
    n2 = f.shape[0]
    bs = n2 // 2
    labels = torch.cat([torch.arange(bs, device=f.device) for _ in range(2)], dim=0)
    labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
    sim = f @ f.T
    mask = torch.eye(n2, dtype=torch.bool, device=f.device)
    labels = labels[~mask].view(n2, -1)
    sim = sim[~mask].view(n2, -1)
    conf = confusion_factor[~mask].view(n2, -1)

    positives = sim[labels.bool()].view(n2, -1)
    negatives = sim[~labels.bool()].view(n2, -1)
    conf_pos = conf[labels.bool()].view(n2, -1)
    conf_neg = conf[~labels.bool()].view(n2, -1)

    logits = torch.cat([positives, negatives], dim=1) / temperature
    conf_ordered = torch.cat([conf_pos, conf_neg], dim=1)
    conf_ordered = conf_ordered / conf_ordered.sum(dim=1, keepdim=True).clamp_min(1e-8)

    target_one_hot = torch.zeros_like(logits)
    target_one_hot[:, 0] = 1.0
    target_smooth = target_one_hot * (1.0 - smoothing) + smoothing * conf_ordered
    return -(target_smooth * F.log_softmax(logits, dim=1)).sum(dim=1).mean()


@torch.no_grad()
def extract_cls_and_uq(
    backbone: nn.Module,
    loader: DataLoader,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    was = backbone.training
    backbone.eval()
    feats, tgts, uqs = [], [], []
    for batch in loader:
        imgs, labels, uq = batch[0].to(DEVICE, non_blocking=True), batch[1], batch[2]
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            cls = backbone(imgs)
        feats.append(F.normalize(cls.float(), dim=-1).cpu().numpy())
        tgts.append(np.asarray(labels.cpu() if torch.is_tensor(labels) else labels, dtype=np.int64).reshape(-1))
        uqs.append(np.asarray(uq.cpu() if torch.is_tensor(uq) else uq, dtype=np.int64).reshape(-1))
    if was:
        backbone.train()
    return (
        np.concatenate(feats, axis=0).astype(np.float32),
        np.concatenate(tgts, axis=0).astype(np.int64),
        np.concatenate(uqs, axis=0).astype(np.int64),
    )


def build_selex_hierarchy(
    x_lab: np.ndarray,
    y_lab: np.ndarray,
    uq_lab: np.ndarray,
    x_du: np.ndarray,
    uq_du: np.ndarray,
    num_classes: int,
    num_known: int,
    seed: int = 0,
    n_levels: int = 3,
) -> Tuple[dict, List[torch.Tensor], List[torch.Tensor]]:
    """Build SelEx multi-level SSKM hierarchy (C, C/2, C/4) mapped by uq_idx."""
    x_all = np.concatenate([x_lab, x_du], axis=0)
    uq_all = np.concatenate([uq_lab, uq_du], axis=0)
    uq_to_pos = {int(u): i for i, u in enumerate(uq_all)}

    preds_list: List[torch.Tensor] = []
    protos_list: List[torch.Tensor] = []
    p0_du = run_sskm_gpu(x_du, x_lab, y_lab, num_classes, num_known, seed=seed)
    p0_all = np.concatenate([y_lab, p0_du], axis=0)
    preds_list.append(torch.as_tensor(p0_all, dtype=torch.long, device=DEVICE))

    def _compute_protos(feats: np.ndarray, preds: np.ndarray, n_c: int) -> torch.Tensor:
        out = np.zeros((n_c, feats.shape[1]), dtype=np.float32)
        for c in range(n_c):
            m = (preds == c)
            if m.any():
                v = feats[m].mean(axis=0)
                out[c] = v / max(float(np.linalg.norm(v)), 1e-12)
        return torch.as_tensor(out, dtype=torch.float32, device=DEVICE)

    protos_list.append(_compute_protos(x_all, p0_all, num_classes))

    cur_c = num_classes
    for lvl in range(1, n_levels):
        cur_c = max(4, cur_c // 2)
        pl = run_greedy_kmeans_gpu(x_all, cur_c, seed=seed + lvl * 13)
        preds_list.append(torch.as_tensor(pl, dtype=torch.long, device=DEVICE))
        protos_list.append(_compute_protos(x_all, pl, cur_c))
    return uq_to_pos, preds_list, protos_list


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("Cross-Host Alo_SelEx Trainer (Plain vs SW-GCD vs NO-PLDA)")
    p.add_argument("--run_name", type=str, required=True)
    p.add_argument("--dataset", type=str, required=True, choices=["aircraft", "scars", "cub", "imagenet_100", "herbarium_19", "cifar100"])
    p.add_argument("--imb_ratio", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--grad_from_block", type=int, default=11)
    p.add_argument("--srd_weight", type=float, default=0.0)
    p.add_argument("--sowf_mode", type=str, default="wiener", choices=["raw", "wiener", "dual_pow", "eb_sat"])
    p.add_argument("--sowf_beta", type=float, default=0.20)
    p.add_argument("--sowf_refresh", type=int, default=0)
    p.add_argument("--anchor_alpha", type=float, default=1.00)
    p.add_argument("--srd_tau_s", type=float, default=0.15)
    p.add_argument("--srd_tau_t", type=float, default=0.10)
    p.add_argument("--adaptive_srd", action="store_true", default=False)
    p.add_argument("--auto_match_tau", action="store_true", default=False)
    p.add_argument("--eval_epochs", type=str, default="30,60,100", help="Comma-separated 1-based milestone epochs")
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
        f"[START SELEX] {args.run_name} | {args.dataset} imb={args.imb_ratio} (C={C}, K={K}) | "
        f"D_L={label_len} D_U={unlabelled_len} Test={len(test_dataset)} | seed={args.seed} ep={args.epochs} "
        f"| srd={args.srd_weight}({args.sowf_mode},a={args.anchor_alpha},R={args.sowf_refresh},tau={args.srd_tau_s}/{args.srd_tau_t},adapt={args.adaptive_srd}) "
        f"| milestones={eval_milestones}",
        flush=True,
    )

    backbone = load_backbone("dinov2_vitb14", pretrained=True).to(DEVICE)
    set_finetune_blocks(backbone, args.grad_from_block)
    projector = DINOHead(in_dim=768, out_dim=16, nlayers=3, bottleneck_dim=256).to(DEVICE)
    projector.last_layer.requires_grad_(False)
    model = nn.Sequential(backbone, projector).to(DEVICE)

    optimizer = SGD(get_params_groups(model), lr=args.lr, momentum=0.9, weight_decay=5e-5)
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 1e-3)
    sup_con_crit = SupConLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    xl0, yl0, uql0 = extract_cls_and_uq(backbone, lab_eval_loader)
    xu0, _, uqu0 = extract_cls_and_uq(backbone, du_eval_loader)
    uq_to_pos, preds_list, protos_list = build_selex_hierarchy(xl0, yl0, uql0, xu0, uqu0, C, K, seed=args.seed)

    use_srd = args.srd_weight > 0.0
    eff_srd_weight = float(args.srd_weight)
    eff_tau_t = float(args.srd_tau_t)
    sowf_buf, ep0_blocks, ep0_norm, ref_blocks, ref_norm = None, None, None, None, None
    if use_srd:
        sowf_buf = OnlineSOWFBuffer(dim=768, mode=args.sowf_mode, shrinkage="oas", dual_beta=args.sowf_beta).to(DEVICE)
        ep0_blocks, ep0_norm = clone_tail_blocks(backbone, args.grad_from_block)
        ref_blocks, ref_norm = clone_tail_blocks(backbone, args.grad_from_block)
        st0 = sowf_buf.refresh(xl0, yl0, xu0, is_epoch0=True)
        if args.adaptive_srd:
            eff_srd_weight = float(args.srd_weight) * ((1.0 - float(st0.get("rho_w", 0.0))) ** 2)
        if args.auto_match_tau and args.sowf_mode == "raw":
            eff_tau_t, ratio = _compute_scale_matched_tau(xl0, yl0, xu0, args.srd_tau_t, dual_beta=args.sowf_beta, seed=args.seed)
            print(f"[AUTO-TAU] raw/sowf std ratio={ratio:.3f} -> eff_tau_t={eff_tau_t:.4f}", flush=True)
        print(f"[SELEX SOWF ep0] mode={args.sowf_mode} rho_w={st0.get('rho_w', 0.0):.3f} eff_w={eff_srd_weight:.3f} eff_tau_t={eff_tau_t:.3f}", flush=True)

    seed_everything(args.seed + 1000)
    t0 = time.time()
    sup_w = 0.35
    milestone_rows: List[Dict] = []

    for epoch in range(args.epochs):
        t_ep = time.time()
        if epoch > 0 and epoch % 10 == 0:
            xl_e, yl_e, uql_e = extract_cls_and_uq(backbone, lab_eval_loader)
            xu_e, _, uqu_e = extract_cls_and_uq(backbone, du_eval_loader)
            uq_to_pos, preds_list, protos_list = build_selex_hierarchy(xl_e, yl_e, uql_e, xu_e, uqu_e, C, K, seed=args.seed + epoch)
            if use_srd and args.sowf_refresh > 0 and (epoch % args.sowf_refresh == 0):
                st_e = sowf_buf.refresh(xl_e, yl_e, xu_e, is_epoch0=False)
                ref_blocks, ref_norm = clone_tail_blocks(backbone, args.grad_from_block)
                print(f"[SELEX SOWF refresh ep{epoch}] mode={args.sowf_mode} rho_w={st_e.get('rho_w', 0.0):.3f}", flush=True)

        model.train()
        m_tot, m_con, m_sup, m_srd, n_st = 0.0, 0.0, 0.0, 0.0, 0
        n_active_lvls = min(len(preds_list), 1 + epoch // 10)

        for batch in train_loader:
            images, class_labels, uq_idxs, mask_lab = batch
            mask_lab = mask_lab[:, 0].to(DEVICE, non_blocking=True).bool()
            class_labels = class_labels.to(DEVICE, non_blocking=True)
            pos_idx = torch.tensor([uq_to_pos[int(u)] for u in uq_idxs.tolist()], dtype=torch.long, device=DEVICE)
            images = torch.cat(images, dim=0).to(DEVICE, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                with torch.no_grad():
                    frozen_x = forward_frozen_prefix(backbone, images, args.grad_from_block)
                s_tok = backbone.norm(forward_blocks_from(frozen_x, backbone, args.grad_from_block))
                s_cls, _ = split_cls_patches(s_tok, backbone)
                proj, _ = projector(s_cls)
                if use_srd:
                    with torch.no_grad():
                        r_cls = forward_tail_cls(frozen_x, ref_blocks, ref_norm, backbone)
                        e0_cls = forward_tail_cls(frozen_x, ep0_blocks, ep0_norm, backbone)
                else:
                    r_cls, e0_cls = None, None
            del images

            s_cls_f = F.normalize(s_cls.float(), dim=-1)
            proj_f = F.normalize(proj.float(), dim=-1)

            with torch.no_grad():
                pair_sim = s_cls_f @ s_cls_f.T
                conf = torch.zeros_like(pair_sim)
                for lvl in range(n_active_lvls):
                    c_lbl = preds_list[lvl][pos_idx].repeat(2)
                    p_sim = s_cls_f @ protos_list[lvl].T
                    conf = conf + (pair_sim > 0.5 * p_sim[:, c_lbl]).float() / (2 ** lvl)
                conf = (conf - conf.min()) / (conf.max() - conf.min() + 1e-7)
                conf = conf / conf.sum(dim=1, keepdim=True).clamp_min(1e-8)

            con_loss = selex_info_nce_label_smoothing(proj_f, conf, temperature=1.0, smoothing=0.5)

            f1n, f2n = proj_f.chunk(2)
            semisup_feats = torch.stack([f1n, f2n], dim=1)
            if mask_lab.any():
                sup_feats = semisup_feats[mask_lab]
                sup_loss = sup_con_crit(sup_feats, labels=class_labels[mask_lab])
            else:
                sup_loss = proj_f.new_tensor(0.0)
            dim = semisup_feats.shape[-1]
            for lvl in range(n_active_lvls):
                sub_d = max(16, int(dim // (2 ** (lvl + 1))))
                sub_f = F.normalize(semisup_feats[:, :, :sub_d], dim=-1)
                sup_loss = sup_loss + sup_con_crit(sub_f, labels=preds_list[lvl][pos_idx]) / (2 ** (lvl + 1))

            loss = (1.0 - sup_w) * con_loss + sup_w * (sup_loss / 2.0)

            if use_srd:
                srd_loss = spectral_relational_distill_loss(
                    s_cls_f, z_ref=r_cls.float(), sowf_buf=sowf_buf, z_ep0=e0_cls.float(),
                    n_views=2, tau_student=args.srd_tau_s, tau_teacher=eff_tau_t,
                    anchor_alpha=args.anchor_alpha, cross_view=True,
                )
                loss = loss + eff_srd_weight * srd_loss
                srd_val = float(srd_loss.item())
            else:
                srd_val = 0.0

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            m_tot += float(loss.item())
            m_con += float(con_loss.item())
            m_sup += float(sup_loss.item())
            m_srd += srd_val
            n_st += 1

        scheduler.step()
        ep1 = epoch + 1
        if ep1 in (1, 5) or ep1 % 10 == 0 or ep1 in eval_milestones:
            vram = torch.cuda.max_memory_allocated() / (1024 ** 2) if DEVICE.type == "cuda" else 0.0
            print(
                f"  ep {ep1:03d}/{args.epochs:03d} | loss={m_tot/n_st:.3f} (con={m_con/n_st:.3f} sup={m_sup/n_st:.3f} srd={m_srd/n_st:.3f}) "
                f"| {time.time()-t_ep:.1f}s | peakVRAM={vram:.0f}MB",
                flush=True,
            )

        if ep1 in eval_milestones:
            xl_f, yl_f, _ = extract_cls_and_uq(backbone, lab_eval_loader)
            xu_f, yu_f, _ = extract_cls_and_uq(backbone, du_eval_loader)
            xt_f, yt_f, _ = extract_cls_and_uq(backbone, test_eval_loader)
            ev = eval_locked_3seed(xl_f, yl_f, xu_f, yu_f, xt_f, yt_f, C=C, K=K, logits_du=None, logits_test=None, seeds=(0, 1, 2))
            row = {
                "run_name": args.run_name, "dataset": args.dataset, "seed": args.seed, "epoch": ep1,
                "sowf_mode": args.sowf_mode, "val_frac": 0.0,
                "eff_srd_w": round(eff_srd_weight, 3), "eff_tau_t": round(eff_tau_t, 4), **ev,
            }
            milestone_rows.append(row)
            print(
                f"  [MILESTONE ep={ep1:03d}] "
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
                lu_z = np.zeros((len(xu_f), C), dtype=np.float32)
                lt_z = np.zeros((len(xt_f), C), dtype=np.float32)
                np.savez_compressed(
                    out_dir / "final_features.npz",
                    x_lab=xl_f, y_lab=yl_f, x_du=xu_f, y_du=yu_f, logits_du=lu_z,
                    x_test=xt_f, y_test=yt_f, logits_test=lt_z, num_known=np.int64(K), num_classes=np.int64(C),
                )
                summary = {
                    "host": "Alo_SelEx", "run_name": args.run_name, "dataset": args.dataset, "imb_ratio": args.imb_ratio,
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
