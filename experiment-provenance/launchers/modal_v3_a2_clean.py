"""Investigation V3 — Clean A2-Fix Re-Run (Official Dual-Branch BaCon on C100-IR50, 15 ep = 375 steps)
Guarantees clean init_bb_state before cloning cl_b0, real EMA dist_prior update every step,
and clean decoupling of CE->CL pseudo-loss (`bacon_cl_no_pseudo` vs `bacon_cl_frozen_ce_bug` vs `bacon_full_ema_prior`).
"""
from __future__ import annotations

import os
from pathlib import Path
import modal

APP_NAME = "v3-a2-clean-l4"
WORKTREE_ROOT = Path(r"D:\gcd-hosts\research_redesign\a6000_worktree")
REMOTE_REPO = "/root/simgcd"
STORAGE_DIR = "/bacon-storage"
DATA_DIR = f"{STORAGE_DIR}/data"
TORCH_CACHE_DIR = f"{STORAGE_DIR}/torch-cache"
OUT_DIR = f"{STORAGE_DIR}/outputs/investigation_v3_a1a2b4"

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


@app.function(image=image, volumes={STORAGE_DIR: storage_volume}, gpu="L4", cpu=4.0, memory=24576, timeout=3600)
def run_a2_clean() -> str:
    import argparse
    import sys
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["TORCH_HOME"] = TORCH_CACHE_DIR
    dino_repo = f"{TORCH_CACHE_DIR}/hub/facebookresearch_dinov2_main"
    dino_weights = f"{TORCH_CACHE_DIR}/hub/checkpoints/dinov2_vitb14_pretrain.pth"
    if os.path.isfile(f"{dino_repo}/hubconf.py"):
        os.environ["SIMGCD_DINO_REPO"] = dino_repo
    if os.path.isfile(dino_weights):
        os.environ["SIMGCD_DINO_WEIGHTS"] = dino_weights
    os.environ["SIMGCD_CIFAR100_ROOT"] = f"{DATA_DIR}/cifar100"
    os.chdir(REMOTE_REPO)
    sys.path.insert(0, REMOTE_REPO)
    os.makedirs(OUT_DIR, exist_ok=True)

    from backbone_adapter import forward_blocks_from, forward_frozen_prefix, load_backbone, set_finetune_blocks, split_cls_patches
    from data.augmentations import get_transform
    from model import ContrastiveLearningViewGenerator, SupConLoss, info_nce_logits
    from sowf_a6000.bacon_modules import (
        BaConProjectionHead,
        CosineClassifier,
        distribution_logit_adjustment,
        distribution_regularizer,
        soft_pseudo_label_contrastive_loss,
    )
    from sowf_a6000.spectral_filter import l2_norm
    from sowf_a6000.swgt_losses import OnlineSOWFBuffer, spectral_relational_distill_loss
    from sowf_a6000.train_bacon_killtest import clone_trainable_tail, forward_tail_cls_grad
    from sowf_a6000.train_simgcd_killtest import _build_cifar100_lt_datasets, clone_tail_blocks, forward_tail_cls, seed_everything

    device = torch.device("cuda")
    seed_everything(0)

    def eval_geom(feats: np.ndarray, y: np.ndarray, K: int):
        xn = l2_norm(feats).astype(np.float32)
        S = xn @ xn.T
        np.fill_diagonal(S, -1e9)
        idx = np.argpartition(-S, kth=5, axis=1)[:, :5]
        nbr_y = y[idx]
        m_k, m_n = y < K, y >= K
        pur_old = 100.0 * float((nbr_y[m_k] == y[m_k, None]).mean())
        pur_new = 100.0 * float((nbr_y[m_n] == y[m_n, None]).mean())
        wrong_n = nbr_y[m_n] != y[m_n, None]
        n2k = 100.0 * float((wrong_n & (nbr_y[m_n] < K)).mean())
        n2n = 100.0 * float((wrong_n & (nbr_y[m_n] >= K)).mean())
        return {"pur5_old": pur_old, "pur5_new": pur_new, "n2k": n2k, "n2n": n2n}

    s_args = argparse.Namespace(dataset_name="cifar100", imb_ratio=50, use_ssb_splits=True, prop_train_labels=0.5, interpolation=3, crop_pct=0.875, image_size=224, n_views=2)
    train_tf, test_tf = get_transform("imagenet", image_size=224, args=s_args)
    train_ds, test_ds, du_ds, lab_ds, K, C = _build_cifar100_lt_datasets(ContrastiveLearningViewGenerator(train_tf, 2), test_tf, 50)

    bb = load_backbone("dinov2_vitb14").to(device)
    set_finetune_blocks(bb, grad_from_block=11)
    init_bb_state = {k: v.detach().cpu().clone() for k, v in bb.state_dict().items()}
    ep0_blocks, ep0_norm = clone_tail_blocks(bb, 11)
    # CLEAN clone from fresh init_bb_state!
    cl_b0, cl_n0 = clone_trainable_tail(bb, 11)
    init_cl_blks = {k: v.detach().cpu().clone() for k, v in cl_b0.state_dict().items()}
    init_ce_head = {k: v.detach().cpu().clone() for k, v in CosineClassifier(768, C, norm_last_layer=True).state_dict().items()}
    init_cl_head = {k: v.detach().cpu().clone() for k, v in BaConProjectionHead(768, 256).state_dict().items()}

    @torch.no_grad()
    def cache_fx(loader):
        bb.eval()
        xs, ys = [], []
        for b in loader:
            imgs = b[0].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                fx = forward_frozen_prefix(bb, imgs, 11)
            xs.append(fx.half().cpu())
            ys.append(np.asarray(b[1].cpu() if torch.is_tensor(b[1]) else b[1], dtype=np.int64).reshape(-1))
        return xs, np.concatenate(ys, axis=0)

    test_fx, yt = cache_fx(DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True))
    lab_fx, yl = cache_fx(DataLoader(lab_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True))
    du_fx, _ = cache_fx(DataLoader(du_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True))

    @torch.no_grad()
    def extract_both(fx_list, cl_blks, cl_nrm):
        bb.eval(); cl_blks.eval()
        f_ce, f_cl = [], []
        for fx in fx_list:
            fxd = fx.to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                ce_tok = bb.norm(forward_blocks_from(fxd, bb, 11))
                ce_c, _ = split_cls_patches(ce_tok, bb)
                cl_c = forward_tail_cls(fxd, cl_blks, cl_nrm, bb)
            f_ce.append(F.normalize(ce_c.float(), dim=-1).cpu().numpy())
            f_cl.append(F.normalize(cl_c.float(), dim=-1).cpu().numpy())
        return np.concatenate(f_ce, axis=0), np.concatenate(f_cl, axis=0)

    _, xl0 = extract_both(lab_fx, cl_b0, cl_n0)
    _, xu0 = extract_both(du_fx, cl_b0, cl_n0)
    sowf_buf = OnlineSOWFBuffer(dim=768, mode="dual_pow", dual_beta=0.20).to(device)
    sowf_buf.refresh(xl0, yl, xu0, is_epoch0=True)

    label_len, unlab_len = len(train_ds.labelled_dataset), len(train_ds.unlabelled_dataset)
    sw_list = [1.0 if i < label_len else label_len / unlab_len for i in range(len(train_ds))]
    tr_loader = DataLoader(train_ds, batch_size=128, sampler=torch.utils.data.WeightedRandomSampler(sw_list, num_samples=len(train_ds), replacement=True, generator=torch.Generator().manual_seed(0)), num_workers=4, pin_memory=True, drop_last=True)
    steps_a2 = []
    with torch.no_grad():
        for ep in range(15):
            for si, b in enumerate(tr_loader):
                if si >= 25: break
                imgs = torch.cat([b[0][0], b[0][1]], dim=0).to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    fx = forward_frozen_prefix(bb, imgs, 11)
                steps_a2.append((fx.half().cpu(), b[1].long(), b[3].squeeze(-1).bool()))

    rows_a2, cl_full_norms = [], []
    eval_steps = {0, 1, 25, 125, 375}
    for br in ["bacon_full_ema_prior", "bacon_no_dist_reg", "bacon_cl_no_pseudo", "bacon_cl_frozen_ce_bug", "bacon_ce_only", "bacon_rand_layerwise", "bacon_swgcd_ema_prior"]:
        bb.load_state_dict(init_bb_state)
        ce_head = CosineClassifier(768, C, norm_last_layer=True).to(device); ce_head.load_state_dict(init_ce_head)
        cl_blks, cl_nrm = clone_trainable_tail(bb, 11); cl_blks.load_state_dict(init_cl_blks)
        cl_head = BaConProjectionHead(768, 256).to(device); cl_head.load_state_dict(init_cl_head)
        opt_ce = torch.optim.SGD([p for p in bb.parameters() if p.requires_grad] + list(ce_head.parameters()), lr=0.1, momentum=0.9, weight_decay=5e-5)
        opt_cl = torch.optim.SGD(list(cl_blks.parameters()) + list(cl_head.parameters()), lr=0.1, momentum=0.9, weight_decay=5e-5)
        sup_con = SupConLoss()
        dist_prior = torch.full((C,), 1.0 / C, device=device)
        rng_r = torch.Generator(device=device).manual_seed(777)

        f_ce0, f_cl0 = extract_both(test_fx, cl_blks, cl_nrm)
        g_ce0, g_cl0 = eval_geom(f_ce0, yt, K), eval_geom(f_cl0, yt, K)
        assert abs(g_cl0["pur5_new"] - g_ce0["pur5_new"]) < 0.01, f"Init mismatch! {g_cl0} vs {g_ce0}"
        rows_a2.append({"branch": br, "step": 0, "prior_entropy": float(-(dist_prior * dist_prior.log()).sum().item()), "cl_old": g_cl0["pur5_old"], "cl_new": g_cl0["pur5_new"], "cl_n2k": g_cl0["n2k"], "cl_n2n": g_cl0["n2n"], "ce_old": g_ce0["pur5_old"], "ce_new": g_ce0["pur5_new"]})

        for st_i, (fx_cpu, y_b, m_lab) in enumerate(steps_a2, start=1):
            if br == "bacon_rand_layerwise":
                with torch.no_grad():
                    for li, p in enumerate(cl_blks.parameters()):
                        v = torch.randn(p.shape, generator=rng_r, device=device, dtype=torch.float32)
                        p.add_((v * (cl_full_norms[st_i - 1][li] / v.norm().clamp_min(1e-12))).to(p.dtype))
            else:
                bb.train(); ce_head.train(); cl_blks.train(); cl_head.train()
                fx = fx_cpu.to(device); y_b = y_b.to(device); m_lab = m_lab.to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    ce_tok = bb.norm(forward_blocks_from(fx, bb, 11))
                    ce_cls, _ = split_cls_patches(ce_tok, bb)
                    logits = ce_head(ce_cls)
                    cl_cls = forward_tail_cls_grad(fx, cl_blks, cl_nrm, bb)
                    cl_proj = cl_head(cl_cls)
                    e0_cls = forward_tail_cls(fx, ep0_blocks, ep0_norm, bb) if br == "bacon_swgcd_ema_prior" else None

                logits_f = logits.float()
                with torch.no_grad():
                    batch_p = (logits_f / 0.1).softmax(dim=-1).mean(dim=0)
                    dist_prior = (0.99 * dist_prior + 0.01 * batch_p).clamp_min(1e-6)
                    dist_prior = dist_prior / dist_prior.sum()

                logit_adj = distribution_logit_adjustment(dist_prior, strength=0.5)
                sup_l = torch.cat([f[m_lab] for f in (logits_f / 0.1 - logit_adj).chunk(2)], dim=0)
                ce_sup = F.cross_entropy(sup_l, y_b[m_lab].repeat(2)) if m_lab.any() else logits_f.new_tensor(0.0)
                p1, p2 = (logits_f / 0.1).chunk(2)
                t1, t2 = (logits_f.detach() / 0.04).softmax(dim=-1).chunk(2)
                ce_unsup = 0.5 * (-(t2 * F.log_softmax(p1, dim=-1)).sum(dim=-1).mean() - (t1 * F.log_softmax(p2, dim=-1)).sum(dim=-1).mean())
                d_reg = distribution_regularizer(logits_f, dist_prior, temperature=0.1, power=1.1)
                loss_ce = 0.35 * ce_sup + 0.65 * ce_unsup + (0.0 if br == "bacon_no_dist_reg" else 1.0 * d_reg)

                proj_n = F.normalize(cl_proj.float(), dim=-1)
                con_l, con_y = info_nce_logits(features=proj_n, device=device)
                cl_info = F.cross_entropy(con_l, con_y)
                sup_p = torch.cat([f[m_lab].unsqueeze(1) for f in proj_n.chunk(2)], dim=1)
                cl_sup = sup_con(sup_p, labels=y_b[m_lab]) if m_lab.sum() >= 2 else logits_f.new_tensor(0.0)
                if br == "bacon_cl_no_pseudo":
                    cl_pseudo = logits_f.new_tensor(0.0)
                else:
                    cl_pseudo = soft_pseudo_label_contrastive_loss(
                        logits=logits_f.detach(), contrastive_features=cl_proj.float(),
                        labeled_targets=y_b, labeled_mask=m_lab, estimated_frequencies=dist_prior,
                        logit_adjustment=logit_adj, num_views=2, temperature=0.1,
                        known_sampling_power=0.8, novel_sampling_power=0.5,
                    )
                loss_cl = 0.35 * cl_sup + 0.65 * (cl_info + 0.5 * cl_pseudo)
                if br == "bacon_swgcd_ema_prior":
                    srd_l = spectral_relational_distill_loss(
                        cl_cls.float(), z_ref=e0_cls.float(), sowf_buf=sowf_buf, z_ep0=e0_cls.float(),
                        n_views=2, tau_student=0.15, tau_teacher=0.10, anchor_alpha=1.0, cross_view=True,
                    )
                    loss_cl = loss_cl + 2.0 * srd_l

                prev_cl = [p.detach().float().clone() for p in cl_blks.parameters()]
                opt_ce.zero_grad(set_to_none=True); opt_cl.zero_grad(set_to_none=True)
                if br not in ("bacon_cl_no_pseudo", "bacon_cl_frozen_ce_bug"):
                    loss_ce.backward(); opt_ce.step()
                if br != "bacon_ce_only":
                    loss_cl.backward(); opt_cl.step()
                if br == "bacon_full_ema_prior":
                    cl_full_norms.append([float((p.detach().float() - pp).norm().item()) for p, pp in zip(cl_blks.parameters(), prev_cl)])

            if st_i in eval_steps:
                f_ce, f_cl = extract_both(test_fx, cl_blks, cl_nrm)
                g_ce, g_cl = eval_geom(f_ce, yt, K), eval_geom(f_cl, yt, K)
                rows_a2.append({"branch": br, "step": st_i, "prior_entropy": float(-(dist_prior * dist_prior.log()).sum().item()), "cl_old": g_cl["pur5_old"], "cl_new": g_cl["pur5_new"], "cl_n2k": g_cl["n2k"], "cl_n2n": g_cl["n2n"], "ce_old": g_ce["pur5_old"], "ce_new": g_ce["pur5_new"]})
        re = rows_a2[-1]
        print(f"  [A2-CLEAN | {br:24s}] ep15: CL Old/New={re['cl_old']:5.2f}/{re['cl_new']:5.2f} (N2K={re['cl_n2k']:4.1f} N2N={re['cl_n2n']:4.1f}) | CE Old/New={re['ce_old']:5.2f}/{re['ce_new']:5.2f} | H(prior)={re['prior_entropy']:.2f}", flush=True)

    pd.DataFrame(rows_a2).to_csv(f"{OUT_DIR}/v3_a2_official_bacon_clean.csv", index=False)
    storage_volume.commit()
    return f"DONE: {OUT_DIR}/v3_a2_official_bacon_clean.csv"


@app.local_entrypoint()
def main():
    print(run_a2_clean.remote())
