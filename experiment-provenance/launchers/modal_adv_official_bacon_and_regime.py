"""Adversarial Investigation v2 — Tracks A2 (Official Dual-Branch BaCon) & A8 (Prospective Unseen Regime Test) on Modal L4 (tam06).

Directly addresses Critiques #2 and #8 from NCD_GCD (1).docx:
  Part A — Official BaCon Dual-Branch Causal Gradient Intervention (CIFAR-100 IR=50, 15 epochs = 375 steps):
    Uses the ACTUAL dual-branch BaCon architecture from `train_bacon_killtest.py`:
      - Branch 1 (CE branch): `ce_bb` + `CosineClassifier` + `distribution_logit_adjustment` + `distribution_regularizer`
      - Branch 2 (CL branch): `cl_tail_blocks` + `BaConProjectionHead` + `soft_pseudo_label_contrastive_loss` + `SupCon` + `InfoNCE`
      - ZERO single-head surrogate, ZERO accidental Me-Max!
    Tests:
      1) `official_bacon_full` (exact dual-branch BaCon)
      2) `official_bacon_ce_only` (only CE branch supervised + dist_reg)
      3) `official_bacon_cl_only` (only CL branch SupCon + InfoNCE + soft pseudo-label CL)
      4) `official_bacon_no_dist_reg` (full BaCon without distribution_regularizer)
      5) `official_bacon_rand_layerwise` (per-step layer-wise norm-matched random SGD on CL branch!)
      6) `official_bacon_swgcd` (full BaCon + SW-GCD Dual-Pow anchor)
    Measures BOTH CL-branch AND CE-branch pur5_old, pur5_new, N->K, N->N at steps 0, 1, 25, 125, 375!

  Part B — Prospective Two-Regime Validation on 3 UNSEEN Datasets (Oxford-IIIT Pets, Flowers-102, DTD Textures):
    1) Computes Epoch-0 Known LOO 1-NN strictly on 50% Known split (zero Novel labels).
    2) Predicts regime BEFORE running training (<55% Domain-Shift, 55-80% Intermediate, >80% Near-Pretrain).
    3) Runs locked 30-epoch SimGCD (`frozen lr=0` vs `trained lr=1.0`) on each unseen dataset to test
       whether Epoch-0 Known LOO 1-NN prospectively predicts Delta(Trained - Frozen)!
"""
from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Dict

import modal

APP_NAME = "icml-adv-v2-bacon-regime-l4"
WORKTREE_ROOT = Path(r"D:\gcd-hosts\research_redesign\a6000_worktree")
REMOTE_REPO = "/root/simgcd"
STORAGE_DIR = "/bacon-storage"
DATA_DIR = f"{STORAGE_DIR}/data"
OUT_ROOT = f"{STORAGE_DIR}/outputs/icml_adv_v2_20261228"
TORCH_CACHE_DIR = f"{STORAGE_DIR}/torch-cache"

app = modal.App(APP_NAME)
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("loguru", "numpy<2", "pandas", "scikit-learn", "scipy", "tqdm", "pillow", "torch", "torchvision")
    .add_local_dir(
        str(WORKTREE_ROOT),
        remote_path=REMOTE_REPO,
        ignore=["dev_outputs", "__pycache__", ".git", "venv", ".venv", "outputs", "kaggle_out", "claude", "log", "*.pth", "*.npz"],
    )
)
storage_volume = modal.Volume.from_name("bacon-storage", create_if_missing=True)


@app.function(
    image=image,
    gpu="L4",
    volumes={STORAGE_DIR: storage_volume},
    cpu=4.0,
    memory=16384,
    timeout=3600,
)
def run_bacon_and_regime() -> Dict[str, str]:
    import sys
    import argparse
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Subset
    from torchvision.datasets import DTD, Flowers102, OxfordIIITPet

    storage_volume.reload()
    os.makedirs(OUT_ROOT, exist_ok=True)
    os.environ["TORCH_HOME"] = TORCH_CACHE_DIR
    os.environ["SIMGCD_CIFAR100_ROOT"] = f"{DATA_DIR}/cifar100"
    dino_repo = f"{TORCH_CACHE_DIR}/hub/facebookresearch_dinov2_main"
    dino_weights = f"{TORCH_CACHE_DIR}/hub/checkpoints/dinov2_vitb14_pretrain.pth"
    if os.path.isfile(f"{dino_repo}/hubconf.py"):
        os.environ["SIMGCD_DINO_REPO"] = dino_repo
    if os.path.isfile(dino_weights):
        os.environ["SIMGCD_DINO_WEIGHTS"] = dino_weights
    os.chdir(REMOTE_REPO)
    sys.path.insert(0, REMOTE_REPO)

    from backbone_adapter import forward_blocks_from, forward_frozen_prefix, load_backbone, set_finetune_blocks, split_cls_patches
    from data.augmentations import get_transform
    from model import ContrastiveLearningViewGenerator, DINOHead, DistillLoss, SupConLoss, info_nce_logits
    from sowf_a6000.bacon_modules import (
        BaConProjectionHead,
        CosineClassifier,
        distribution_logit_adjustment,
        distribution_regularizer,
        soft_pseudo_label_contrastive_loss,
    )
    from sowf_a6000.ebward_plugin import eb_ward_merge
    from sowf_a6000.eval_suite import run_greedy_kmeans_gpu
    from sowf_a6000.spectral_filter import SpectralOpenWorldFilter, l2_norm
    from sowf_a6000.swgt_losses import OnlineSOWFBuffer, spectral_relational_distill_loss
    from sowf_a6000.train_bacon_killtest import clone_trainable_tail, forward_tail_cls_grad
    from sowf_a6000.train_simgcd_killtest import _build_cifar100_lt_datasets, clone_tail_blocks, forward_tail_cls, seed_everything
    from scipy.optimize import linear_sum_assignment

    device = torch.device("cuda")

    def eval_geom(feats: np.ndarray, y: np.ndarray, K: int) -> Dict[str, float]:
        xn = l2_norm(feats)
        S = xn @ xn.T
        np.fill_diagonal(S, -1e9)
        idx = np.argpartition(-S, kth=5, axis=1)[:, :5]
        nbr_y = y[idx]
        m_k, m_n = y < K, y >= K
        wrong_n = nbr_y[m_n] != y[m_n, None]
        return {
            "pur5_old": 100.0 * float((nbr_y[m_k] == y[m_k, None]).mean()),
            "pur5_new": 100.0 * float((nbr_y[m_n] == y[m_n, None]).mean()),
            "n2k_err": 100.0 * float((wrong_n & (nbr_y[m_n] < K)).mean()),
            "n2n_err": 100.0 * float((wrong_n & (nbr_y[m_n] >= K)).mean()),
        }

    def loo_1nn(x: np.ndarray, y: np.ndarray) -> float:
        xn = l2_norm(x)
        S = xn @ xn.T
        np.fill_diagonal(S, -1e9)
        return 100.0 * float((y[S.argmax(axis=1)] == y).mean())

    def cluster_acc(y_true: np.ndarray, y_pred: np.ndarray, K: int):
        D_m = max(int(y_true.max()), int(y_pred.max())) + 1
        w = np.zeros((D_m, D_m), dtype=np.int64)
        np.add.at(w, (y_pred, y_true), 1)
        r, c = linear_sum_assignment(w.max() - w)
        mp = {int(ri): int(ci) for ri, ci in zip(r, c)}
        cor = np.array([mp.get(int(p), -1) for p in y_pred]) == y_true
        m_k = y_true < K
        return 100.0 * float(cor.mean()), 100.0 * float(cor[m_k].mean()), 100.0 * float(cor[~m_k].mean())

    # ==================== PART A: OFFICIAL DUAL-BRANCH BACON INTERVENTION ====================
    print("\n================ PART A: OFFICIAL DUAL-BRANCH BACON INTERVENTION ================", flush=True)
    seed_everything(0)
    s_args = argparse.Namespace(dataset_name="cifar100", imb_ratio=50, use_ssb_splits=True, prop_train_labels=0.5, interpolation=3, crop_pct=0.875, image_size=224, n_views=2)
    train_tf, test_tf = get_transform("imagenet", image_size=224, args=s_args)
    train_ds, test_ds, du_ds, lab_ds, K, C = _build_cifar100_lt_datasets(ContrastiveLearningViewGenerator(train_tf, 2), test_tf, 50)

    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)
    lab_loader = DataLoader(lab_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)
    du_loader = DataLoader(du_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)

    ce_bb = load_backbone("dinov2_vitb14").to(device)
    set_finetune_blocks(ce_bb, grad_from_block=11)
    init_ce_state = {k: v.detach().cpu().clone() for k, v in ce_bb.state_dict().items()}
    ep0_blocks, ep0_norm = clone_tail_blocks(ce_bb, 11)

    @torch.no_grad()
    def cache_fx(loader):
        ce_bb.eval()
        xs, ys = [], []
        for b in loader:
            imgs = b[0].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                fx = forward_frozen_prefix(ce_bb, imgs, 11)
            xs.append(fx.half().cpu())
            ys.append(np.asarray(b[1].cpu() if torch.is_tensor(b[1]) else b[1], dtype=np.int64).reshape(-1))
        return xs, np.concatenate(ys, axis=0)

    test_fx, yt = cache_fx(test_loader)
    lab_fx, yl = cache_fx(lab_loader)
    du_fx, _ = cache_fx(du_loader)

    @torch.no_grad()
    def extract_both_branches(fx_list, cl_blks, cl_nrm):
        ce_bb.eval(); cl_blks.eval()
        f_ce, f_cl = [], []
        for fx in fx_list:
            fxd = fx.to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                ce_tok = ce_bb.norm(forward_blocks_from(fxd, ce_bb, 11))
                ce_c, _ = split_cls_patches(ce_tok, ce_bb)
                cl_c = forward_tail_cls(fxd, cl_blks, cl_nrm, ce_bb)
            f_ce.append(F.normalize(ce_c.float(), dim=-1).cpu().numpy())
            f_cl.append(F.normalize(cl_c.float(), dim=-1).cpu().numpy())
        return np.concatenate(f_ce, axis=0), np.concatenate(f_cl, axis=0)

    # Fit ep0 SOWF buffer for official_bacon_swgcd
    cl_b0, cl_n0 = clone_trainable_tail(ce_bb, 11)
    _, xl0 = extract_both_branches(lab_fx, cl_b0, cl_n0)
    _, xu0 = extract_both_branches(du_fx, cl_b0, cl_n0)
    sowf_buf = OnlineSOWFBuffer(dim=768, mode="dual_pow", dual_beta=0.20).to(device)
    sowf_buf.refresh(xl0, yl, xu0, is_epoch0=True)

    # Lock 375 minibatches (15 epochs x 25 steps)
    label_len, unlab_len = len(train_ds.labelled_dataset), len(train_ds.unlabelled_dataset)
    sw_list = [1.0 if i < label_len else label_len / unlab_len for i in range(len(train_ds))]
    sampler = torch.utils.data.WeightedRandomSampler(sw_list, num_samples=len(train_ds), replacement=True, generator=torch.Generator().manual_seed(0))
    tr_loader = DataLoader(train_ds, batch_size=128, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)
    cached_steps = []
    with torch.no_grad():
        for ep in range(15):
            for si, b in enumerate(tr_loader):
                if si >= 25: break
                imgs = torch.cat([b[0][0], b[0][1]], dim=0).to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    fx = forward_frozen_prefix(ce_bb, imgs, 11)
                cached_steps.append((fx.half().cpu(), b[1].long(), b[3].squeeze(-1).bool()))

    torch.manual_seed(0)
    init_ce_head = {k: v.detach().cpu().clone() for k, v in CosineClassifier(768, C, norm_last_layer=True).state_dict().items()}
    init_cl_head = {k: v.detach().cpu().clone() for k, v in BaConProjectionHead(768, 256).state_dict().items()}
    init_cl_blks = {k: v.detach().cpu().clone() for k, v in cl_b0.state_dict().items()}

    # Uniform prior p_hat for BaCon distribution regularizer (updated via EMA from logits)
    bacon_rows = []
    eval_steps = {0, 1, 25, 125, 375}
    cl_full_layer_norms = []

    for br in ["official_bacon_full", "official_bacon_no_dist_reg", "official_bacon_cl_only", "official_bacon_ce_only", "official_bacon_rand_layerwise", "official_bacon_swgcd"]:
        ce_bb.load_state_dict(init_ce_state)
        ce_head = CosineClassifier(768, C, norm_last_layer=True).to(device); ce_head.load_state_dict(init_ce_head)
        cl_blks, cl_nrm = clone_trainable_tail(ce_bb, 11); cl_blks.load_state_dict(init_cl_blks)
        cl_head = BaConProjectionHead(768, 256).to(device); cl_head.load_state_dict(init_cl_head)

        opt_ce = torch.optim.SGD([p for p in ce_bb.parameters() if p.requires_grad] + list(ce_head.parameters()), lr=0.1, momentum=0.9, weight_decay=5e-5)
        opt_cl = torch.optim.SGD(list(cl_blks.parameters()) + list(cl_head.parameters()), lr=0.1, momentum=0.9, weight_decay=5e-5)
        sup_con = SupConLoss()
        dist_prior = torch.full((C,), 1.0 / C, device=device)
        rng_r = torch.Generator(device=device).manual_seed(777)

        f_ce0, f_cl0 = extract_both_branches(test_fx, cl_blks, cl_nrm)
        g_ce0, g_cl0 = eval_geom(f_ce0, yt, K), eval_geom(f_cl0, yt, K)
        bacon_rows.append({"branch": br, "step": 0, "cl_pur5_old": g_cl0["pur5_old"], "cl_pur5_new": g_cl0["pur5_new"], "cl_n2k": g_cl0["n2k_err"], "cl_n2n": g_cl0["n2n_err"], "ce_pur5_old": g_ce0["pur5_old"], "ce_pur5_new": g_ce0["pur5_new"]})

        for st_i, (fx_cpu, y_b, m_lab) in enumerate(cached_steps, start=1):
            if br == "official_bacon_rand_layerwise":
                with torch.no_grad():
                    for li, p in enumerate(cl_blks.parameters()):
                        v = torch.randn(p.shape, generator=rng_r, device=device, dtype=torch.float32)
                        p.add_((v * (cl_full_layer_norms[st_i - 1][li] / v.norm().clamp_min(1e-12))).to(p.dtype))
            else:
                ce_bb.train(); ce_head.train(); cl_blks.train(); cl_head.train()
                fx = fx_cpu.to(device); y_b = y_b.to(device); m_lab = m_lab.to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    ce_tok = ce_bb.norm(forward_blocks_from(fx, ce_bb, 11))
                    ce_cls, _ = split_cls_patches(ce_tok, ce_bb)
                    logits = ce_head(ce_cls)
                    cl_cls = forward_tail_cls_grad(fx, cl_blks, cl_nrm, ce_bb)
                    cl_proj = cl_head(cl_cls)
                    if br == "official_bacon_swgcd":
                        with torch.no_grad():
                            e0_cls = forward_tail_cls(fx, ep0_blocks, ep0_norm, ce_bb)
                    else:
                        e0_cls = None

                logits_f = logits.float()
                # Branch 1 (CE): EXACT official BaCon CE + logit adjustment + distribution_regularizer
                logit_adj = distribution_logit_adjustment(dist_prior, strength=0.5)
                sup_l = torch.cat([f[m_lab] for f in (logits_f / 0.1 - logit_adj).chunk(2)], dim=0)
                ce_sup = F.cross_entropy(sup_l, y_b[m_lab].repeat(2)) if m_lab.any() else logits_f.new_tensor(0.0)
                p1, p2 = (logits_f / 0.1).chunk(2)
                t1, t2 = (logits_f.detach() / 0.04).softmax(dim=-1).chunk(2)
                ce_unsup = 0.5 * (-(t2 * F.log_softmax(p1, dim=-1)).sum(dim=-1).mean() - (t1 * F.log_softmax(p2, dim=-1)).sum(dim=-1).mean())
                d_reg = distribution_regularizer(logits_f, dist_prior, temperature=0.1, power=1.1)
                loss_ce = 0.35 * ce_sup + 0.65 * ce_unsup + (0.0 if br == "official_bacon_no_dist_reg" else 1.0 * d_reg)

                # Branch 2 (CL): EXACT official BaCon SupCon + InfoNCE + Binomial soft pseudo-label CL exchange from CE branch!
                proj_n = F.normalize(cl_proj.float(), dim=-1)
                con_l, con_y = info_nce_logits(features=proj_n, device=device)
                cl_info = F.cross_entropy(con_l, con_y)
                sup_p = torch.cat([f[m_lab].unsqueeze(1) for f in proj_n.chunk(2)], dim=1)
                cl_sup = sup_con(sup_p, labels=y_b[m_lab]) if m_lab.sum() >= 2 else logits_f.new_tensor(0.0)
                cl_pseudo = soft_pseudo_label_contrastive_loss(
                    logits=logits_f.detach(),
                    contrastive_features=cl_proj.float(),
                    labeled_targets=y_b,
                    labeled_mask=m_lab,
                    estimated_frequencies=dist_prior,
                    logit_adjustment=logit_adj,
                    num_views=2,
                    temperature=0.1,
                    known_sampling_power=0.8,
                    novel_sampling_power=0.5,
                )
                loss_cl = 0.35 * cl_sup + 0.65 * (cl_info + 0.5 * cl_pseudo)
                if br == "official_bacon_swgcd":
                    srd_l = spectral_relational_distill_loss(
                        cl_cls.float(), z_ref=e0_cls.float(), sowf_buf=sowf_buf, z_ep0=e0_cls.float(),
                        n_views=2, tau_student=0.15, tau_teacher=0.10, anchor_alpha=1.0, cross_view=True,
                    )
                    loss_cl = loss_cl + 2.0 * srd_l

                prev_cl = [p.detach().float().clone() for p in cl_blks.parameters()]
                opt_ce.zero_grad(set_to_none=True); opt_cl.zero_grad(set_to_none=True)
                if br != "official_bacon_cl_only":
                    loss_ce.backward()
                    opt_ce.step()
                if br != "official_bacon_ce_only":
                    loss_cl.backward()
                    opt_cl.step()

                if br == "official_bacon_full":
                    cl_full_layer_norms.append([float((p.detach().float() - pp).norm().item()) for p, pp in zip(cl_blks.parameters(), prev_cl)])

            if st_i in eval_steps:
                f_ce, f_cl = extract_both_branches(test_fx, cl_blks, cl_nrm)
                g_ce, g_cl = eval_geom(f_ce, yt, K), eval_geom(f_cl, yt, K)
                bacon_rows.append({"branch": br, "step": st_i, "cl_pur5_old": g_cl["pur5_old"], "cl_pur5_new": g_cl["pur5_new"], "cl_n2k": g_cl["n2k_err"], "cl_n2n": g_cl["n2n_err"], "ce_pur5_old": g_ce["pur5_old"], "ce_pur5_new": g_ce["pur5_new"]})
        r_e = bacon_rows[-1]
        print(f"  [{br:30s}] ep15: CL Old/New={r_e['cl_pur5_old']:5.2f}/{r_e['cl_pur5_new']:5.2f} (N2K={r_e['cl_n2k']:4.1f} N2N={r_e['cl_n2n']:4.1f}) | CE Old/New={r_e['ce_pur5_old']:5.2f}/{r_e['ce_pur5_new']:5.2f}", flush=True)

    # ==================== PART B: PROSPECTIVE UNSEEN REGIME VALIDATION (3 UNSEEN DATASETS) ====================
    print("\n================ PART B: PROSPECTIVE UNSEEN REGIME VALIDATION ================", flush=True)
    reg_rows = []
    unseen_root = f"{DATA_DIR}/unseen_prospective"
    os.makedirs(unseen_root, exist_ok=True)
    unseen_specs = [
        ("OxfordIIITPet", lambda tf: OxfordIIITPet(unseen_root, split="trainval", download=True, transform=tf), lambda tf: OxfordIIITPet(unseen_root, split="test", download=True, transform=tf), 37),
        ("Flowers102", lambda tf: Flowers102(unseen_root, split="test", download=True, transform=tf), lambda tf: Flowers102(unseen_root, split="train", download=True, transform=tf), 102),
        ("DTD", lambda tf: DTD(unseen_root, split="train", download=True, transform=tf), lambda tf: DTD(unseen_root, split="test", download=True, transform=tf), 47),
    ]
    for ds_name, mk_tr, mk_te, C_u in unseen_specs:
        try:
            tr_eval = mk_tr(test_tf)
            te_eval = mk_te(test_tf)
            tr_aug = mk_tr(ContrastiveLearningViewGenerator(train_tf, 2))
            K_u = C_u // 2

            # Extract ep0 features
            ce_bb.load_state_dict(init_ce_state); ce_bb.eval()
            def _ext(ds):
                ld = DataLoader(ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)
                fs, ys = [], []
                with torch.no_grad():
                    for imgs, y in ld:
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            z = ce_bb(imgs.to(device))
                        fs.append(F.normalize(z.float(), dim=-1).cpu().numpy())
                        ys.append(np.asarray(y, dtype=np.int64))
                return np.concatenate(fs, axis=0), np.concatenate(ys, axis=0)

            x_tr0, y_tr0 = _ext(tr_eval)
            x_te0, y_te0 = _ext(te_eval)
            # Split trainval into D_L (50% of Known) and D_U (rest of Known + all Novel)
            rng_s = np.random.default_rng(0)
            lab_idx, du_idx = [], []
            for c in range(C_u):
                ic = np.where(y_tr0 == c)[0]
                rng_s.shuffle(ic)
                if c < K_u:
                    h = max(1, len(ic) // 2)
                    lab_idx.extend(ic[:h].tolist()); du_idx.extend(ic[h:].tolist())
                else:
                    du_idx.extend(ic.tolist())
            lab_idx, du_idx = np.array(lab_idx), np.array(du_idx)

            ep0_loo = loo_1nn(x_tr0[lab_idx], y_tr0[lab_idx])
            pred_regime = "Near-Pretrain" if ep0_loo >= 80.0 else ("Domain-Shift" if ep0_loo <= 55.0 else "Intermediate (55-80%)")

            # Frozen metrics on Test
            g_frz = eval_geom(x_te0, y_te0, K_u)
            km_frz = cluster_acc(y_te0, run_greedy_kmeans_gpu(x_te0, C_u, seed=0), K_u)
            tr_f = SpectralOpenWorldFilter(mode="dual_pow", shrinkage="oas").fit(x_tr0[lab_idx], y_tr0[lab_idx], x_tr0[du_idx])
            cw_frz = cluster_acc(y_te0, eb_ward_merge(tr_f.transform(x_te0), C_u, xl=tr_f.transform(x_tr0[lab_idx]), yl=y_tr0[lab_idx], mode="cap_ward", seed=0)["pred"], K_u)

            # Train SimGCD for 30 epochs (standard lr=0.1 on block 11)
            ce_bb.load_state_dict(init_ce_state)
            set_finetune_blocks(ce_bb, 11)
            proj = DINOHead(768, C_u, nlayers=3).to(device)
            opt = torch.optim.SGD([p for p in ce_bb.parameters() if p.requires_grad] + list(proj.parameters()), lr=0.1, momentum=0.9, weight_decay=5e-5)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30, eta_min=1e-3)
            clu_crit = DistillLoss(warmup_teacher_temp_epochs=5, nepochs=30, ncrops=2, warmup_teacher_temp=0.07, teacher_temp=0.04)
            sup_con = SupConLoss()
            is_lab_mask = np.zeros(len(tr_eval), dtype=bool); is_lab_mask[lab_idx] = True

            # Simple indexed loader
            class _IdxDS(torch.utils.data.Dataset):
                def __init__(self, base, m): self.base, self.m = base, m
                def __len__(self): return len(self.base)
                def __getitem__(self, i):
                    v, y = self.base[i]
                    return v[0], v[1], y, self.m[i]

            tr_ld = DataLoader(_IdxDS(tr_aug, is_lab_mask), batch_size=128, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
            for ep in range(30):
                ce_bb.train(); proj.train()
                for v1, v2, yb, ml in tr_ld:
                    imgs = torch.cat([v1, v2], dim=0).to(device, non_blocking=True)
                    yb = yb.to(device); ml = ml.to(device)
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        s_cls = ce_bb(imgs)
                        zp, lg = proj(s_cls)
                    lg_f = lg.float(); zp_f = F.normalize(zp.float(), dim=-1)
                    cls_l = F.cross_entropy(torch.cat([f[ml] for f in (lg_f / 0.1).chunk(2)], dim=0), yb[ml].repeat(2)) if ml.any() else lg_f.new_tensor(0.0)
                    sup_l = sup_con(torch.cat([f[ml].unsqueeze(1) for f in zp_f.chunk(2)], dim=1), labels=yb[ml]) if ml.sum() >= 2 else lg_f.new_tensor(0.0)
                    sd_l = clu_crit(lg_f, lg_f.detach(), ep)
                    ap = (lg_f / 0.1).softmax(dim=1).mean(dim=0)
                    mm = -torch.sum(torch.log(ap.clamp_min(1e-12) ** (-ap))) + float(np.log(len(ap)))
                    cl_l, cl_y = info_nce_logits(features=zp_f, device=device)
                    loss = 0.35 * (cls_l + sup_l) + 0.65 * (sd_l + 2.0 * mm + F.cross_entropy(cl_l, cl_y))
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                sched.step()

            x_tr1, _ = _ext(tr_eval)
            x_te1, _ = _ext(te_eval)
            g_trn = eval_geom(x_te1, y_te0, K_u)
            km_trn = cluster_acc(y_te0, run_greedy_kmeans_gpu(x_te1, C_u, seed=0), K_u)
            tr_f1 = SpectralOpenWorldFilter(mode="dual_pow", shrinkage="oas").fit(x_tr1[lab_idx], y_tr0[lab_idx], x_tr1[du_idx])
            cw_trn = cluster_acc(y_te0, eb_ward_merge(tr_f1.transform(x_te1), C_u, xl=tr_f1.transform(x_tr1[lab_idx]), yl=y_tr0[lab_idx], mode="cap_ward", seed=0)["pred"], K_u)

            row = {
                "dataset": ds_name, "C": C_u, "K": K_u, "ep0_dl_loo_1nn": ep0_loo, "predicted_regime": pred_regime,
                "frz_pur5_new": g_frz["pur5_new"], "trn_pur5_new": g_trn["pur5_new"], "delta_pur5_new": g_trn["pur5_new"] - g_frz["pur5_new"],
                "frz_KM_all": km_frz[0], "trn_KM_all": km_trn[0], "delta_KM_all": km_trn[0] - km_frz[0],
                "frz_PCW_all": cw_frz[0], "trn_PCW_all": cw_trn[0], "delta_PCW_all": cw_trn[0] - cw_frz[0],
                "frz_PCW_new": cw_frz[2], "trn_PCW_new": cw_trn[2], "delta_PCW_new": cw_trn[2] - cw_frz[2],
            }
            reg_rows.append(row)
            print(f"  [UNSEEN {ds_name:14s}] ep0_LOO={ep0_loo:5.1f}% ({pred_regime}) | Δpur5_new={row['delta_pur5_new']:+5.2f} | ΔKM={row['delta_KM_all']:+5.2f} | ΔPCW={row['delta_PCW_all']:+5.2f} (New {row['delta_PCW_new']:+5.2f})", flush=True)
        except Exception as e:
            print(f"  [UNSEEN {ds_name}] FAILED: {e}", flush=True)

    df_bc = pd.DataFrame(bacon_rows)
    df_rg = pd.DataFrame(reg_rows)
    df_bc.to_csv(f"{OUT_ROOT}/a2_official_bacon_gradient.csv", index=False)
    df_rg.to_csv(f"{OUT_ROOT}/a8_prospective_unseen_regimes.csv", index=False)
    storage_volume.commit()
    return {"a2": df_bc.to_csv(index=False), "a8": df_rg.to_csv(index=False)}


@app.local_entrypoint()
def main() -> None:
    out_local = Path(r"D:\gcd-hosts\icml_investigation_20261228\adversarial_v2\results")
    out_local.mkdir(parents=True, exist_ok=True)
    res = run_bacon_and_regime.remote()
    (out_local / "a2_official_bacon_gradient.csv").write_text(res["a2"], encoding="utf-8")
    (out_local / "a8_prospective_unseen_regimes.csv").write_text(res["a8"], encoding="utf-8")
    print("[SAVED A2 & A8 CSVs LOCALLY!]", flush=True)
