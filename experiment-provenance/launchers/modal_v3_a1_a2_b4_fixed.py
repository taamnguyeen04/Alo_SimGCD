"""Investigation V3 — Modal L4 Script:
  1. A1-Fix (SimGCD C100-IR50, 2 seeds x 15 ep = 375 steps):
     - Fixes `known_perm` bug: explicitly separates `ce_class_renamed` vs TRUE `ce_sample_shuffled_fixed` (same target across views & epochs, preserves histogram) vs `ce_random_per_step`.
     - Adds Leave-One-Out ablations from `full_simgcd` (B7): `full_minus_ce`, `full_minus_supcon`, `full_minus_selfdistill`, `full_minus_infonce`, `full_minus_memax`.
  2. A2-Fix (Official Dual-Branch BaCon C100-IR50, 15 ep = 375 steps):
     - Fixes `dist_prior` EMA update every step (no longer frozen uniform!).
     - Cleanly decouples `CE->CL` pseudo-loss: `cl_no_pseudo` vs `cl_with_frozen_ce` vs `full_bacon` vs `no_dist_reg` vs `ce_only` vs `rand_layerwise` vs `swgcd`.
  3. B4-Swap (Aircraft IR10 SimGCD, 15 ep = 375 steps):
     - Decouples teacher neighbor RANKING vs teacher distribution SHARPNESS/ENTROPY:
       `raw_cal`, `spectral_dual_pow`, `raw_rank_spectral_probs`, `spectral_rank_raw_probs`.
"""
from __future__ import annotations

import os
from pathlib import Path
import modal

APP_NAME = "v3-a1a2b4-fixed-l4"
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


def _setup_env():
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["TORCH_HOME"] = TORCH_CACHE_DIR
    dino_repo = f"{TORCH_CACHE_DIR}/hub/facebookresearch_dinov2_main"
    dino_weights = f"{TORCH_CACHE_DIR}/hub/checkpoints/dinov2_vitb14_pretrain.pth"
    if os.path.isfile(f"{dino_repo}/hubconf.py"):
        os.environ["SIMGCD_DINO_REPO"] = dino_repo
    if os.path.isfile(dino_weights):
        os.environ["SIMGCD_DINO_WEIGHTS"] = dino_weights
    os.environ["SIMGCD_CIFAR100_ROOT"] = f"{DATA_DIR}/cifar100"
    os.environ["SIMGCD_AIRCRAFT_ROOT"] = (
        f"{DATA_DIR}/aircraft/fgvc-aircraft-2013b"
        if os.path.isdir(f"{DATA_DIR}/aircraft/fgvc-aircraft-2013b/data/images")
        else f"{DATA_DIR}/aircraft"
    )


@app.function(image=image, volumes={STORAGE_DIR: storage_volume}, gpu="L4", cpu=4.0, memory=24576, timeout=7200)
def run_a1_a2_b4() -> str:
    import argparse
    import sys
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from sklearn.metrics import adjusted_rand_score

    _setup_env()
    os.chdir(REMOTE_REPO)
    sys.path.insert(0, REMOTE_REPO)
    os.makedirs(OUT_DIR, exist_ok=True)

    from backbone_adapter import forward_blocks_from, forward_frozen_prefix, load_backbone, set_finetune_blocks, split_cls_patches
    from data.augmentations import get_transform
    from data.get_datasets import get_datasets
    from model import ContrastiveLearningViewGenerator, DINOHead, DistillLoss, SupConLoss, info_nce_logits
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
    from sowf_a6000.train_simgcd_killtest import (
        _build_cifar100_lt_datasets,
        clone_tail_blocks,
        forward_tail_cls,
        seed_everything,
    )

    device = torch.device("cuda")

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

    # ==================== SHARED C100-IR50 DATA & BACKBONE ====================
    s_args = argparse.Namespace(dataset_name="cifar100", imb_ratio=50, use_ssb_splits=True, prop_train_labels=0.5, interpolation=3, crop_pct=0.875, image_size=224, n_views=2)
    train_tf, test_tf = get_transform("imagenet", image_size=224, args=s_args)
    train_ds, test_ds, du_ds, lab_ds, K, C = _build_cifar100_lt_datasets(ContrastiveLearningViewGenerator(train_tf, 2), test_tf, 50)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)
    lab_loader = DataLoader(lab_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)
    du_loader = DataLoader(du_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)

    bb = load_backbone("dinov2_vitb14").to(device)
    set_finetune_blocks(bb, grad_from_block=11)
    init_bb_state = {k: v.detach().cpu().clone() for k, v in bb.state_dict().items()}
    ep0_blocks, ep0_norm = clone_tail_blocks(bb, 11)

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

    test_fx, yt = cache_fx(test_loader)
    lab_fx, yl = cache_fx(lab_loader)
    du_fx, _ = cache_fx(du_loader)

    @torch.no_grad()
    def extract_cls(fx_list):
        bb.eval()
        out = []
        for fx in fx_list:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                tok = bb.norm(forward_blocks_from(fx.to(device), bb, 11))
                c_tok, _ = split_cls_patches(tok, bb)
            out.append(F.normalize(c_tok.float(), dim=-1).cpu().numpy())
        return np.concatenate(out, axis=0)

    def get_bb_params():
        return [p for p in bb.parameters() if p.requires_grad]

    def get_bb_vec():
        return torch.cat([p.detach().float().reshape(-1) for p in get_bb_params()])

    # ==================== PART 1: A1-FIX (SAMPLE-SHUFFLE + LOO ABLATION) ====================
    print("\n================ [A1-FIX] SAMPLE-SHUFFLE + LEAVE-ONE-OUT ABLATION ================", flush=True)
    rows_a1 = []
    eval_steps = {0, 1, 25, 125, 375}
    n_epochs, steps_per_ep = 15, 25

    for seed in [0, 1]:
        seed_everything(seed)
        label_len, unlab_len = len(train_ds.labelled_dataset), len(train_ds.unlabelled_dataset)
        sw_list = [1.0 if i < label_len else label_len / unlab_len for i in range(len(train_ds))]
        sampler = torch.utils.data.WeightedRandomSampler(sw_list, num_samples=len(train_ds), replacement=True, generator=torch.Generator().manual_seed(seed))
        tr_loader = DataLoader(train_ds, batch_size=128, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)

        # Cache 375 batches WITH uq_idx (sample IDs!) so sample-level shuffle is 100% fixed across epochs!
        bb.load_state_dict(init_bb_state); bb.eval()
        cached_steps = []
        uq_to_true = {}
        with torch.no_grad():
            for ep in range(n_epochs):
                for si, b in enumerate(tr_loader):
                    if si >= steps_per_ep: break
                    imgs = torch.cat([b[0][0], b[0][1]], dim=0).to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        fx = forward_frozen_prefix(bb, imgs, 11)
                    yb_c, uqb_c, ml_c = b[1].long(), b[2].long(), b[3].squeeze(-1).bool()
                    for u_v, y_v in zip(uqb_c[ml_c].tolist(), yb_c[ml_c].tolist()):
                        uq_to_true[int(u_v)] = int(y_v)
                    cached_steps.append((fx.half().cpu(), yb_c, uqb_c, ml_c))

        # Build FIXED sample-ID -> shuffled-label map over ALL seen labeled sample IDs (preserves exact histogram!)
        rng_sh = np.random.default_rng(20260 + seed)
        uniq_uqs = sorted(uq_to_true.keys())
        lab_targets = np.array([uq_to_true[u] for u in uniq_uqs], dtype=np.int64)
        sample_shuf_targets = rng_sh.permutation(lab_targets)
        ari_shuf = float(adjusted_rand_score(lab_targets, sample_shuf_targets))
        same_pair_rate = float(np.mean(sample_shuf_targets == lab_targets))
        print(f"  [Seed {seed}] Sample-level shuffle diagnostics: N_uniq_lab={len(uniq_uqs)}, ARI={ari_shuf:.5f}, exact_match={same_pair_rate:.4f}, hist_equal={np.array_equal(np.bincount(lab_targets, minlength=K), np.bincount(sample_shuf_targets, minlength=K))}", flush=True)
        uq_to_shuf = {int(u): int(y_s) for u, y_s in zip(uniq_uqs, sample_shuf_targets)}
        known_perm = torch.from_numpy(np.random.default_rng(1000 + seed).permutation(K)).long()

        torch.manual_seed(100 + seed)
        init_proj = {k: v.detach().cpu().clone() for k, v in DINOHead(768, C, nlayers=3).state_dict().items()}
        init_vec = get_bb_vec().clone()

        full_layer_norms, unsup_step_norms = [], []
        branches = [
            "full_simgcd", "unsup_only", "rand_layerwise",
            "ce_only_normU", "ce_class_renamed_normU", "ce_sample_shuffled_fixed_normU", "ce_random_per_step_normU",
            "full_minus_ce", "full_minus_supcon", "full_minus_selfdistill", "full_minus_infonce", "full_minus_memax",
        ]
        for br in branches:
            bb.load_state_dict(init_bb_state)
            proj = DINOHead(768, C, nlayers=3).to(device); proj.load_state_dict(init_proj)
            opt = torch.optim.SGD(get_bb_params() + list(proj.parameters()), lr=0.1, momentum=0.9, weight_decay=5e-5)
            cluster_crit = DistillLoss(warmup_teacher_temp_epochs=5, nepochs=100, ncrops=2, warmup_teacher_temp=0.07, teacher_temp=0.04)
            sup_con = SupConLoss()
            rng_r = torch.Generator(device=device).manual_seed(5000 + seed)

            g0 = eval_geom(extract_cls(test_fx), yt, K)
            rows_a1.append({"seed": seed, "branch": br, "step": 0, "l2_disp": 0.0, **g0})

            for st_i, (fx_cpu, y_b, uq_b, m_lab) in enumerate(cached_steps, start=1):
                bb.train(); proj.train()
                if br == "rand_layerwise":
                    with torch.no_grad():
                        for li, p in enumerate(get_bb_params()):
                            v = torch.randn(p.shape, generator=rng_r, device=device, dtype=torch.float32)
                            p.add_((v * (full_layer_norms[st_i - 1][li] / v.norm().clamp_min(1e-12))).to(p.dtype))
                else:
                    fx = fx_cpu.to(device); y_b = y_b.to(device); m_lab = m_lab.to(device)
                    ep_idx = (st_i - 1) // steps_per_ep
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        tok = bb.norm(forward_blocks_from(fx, bb, 11))
                        s_cls, _ = split_cls_patches(tok, bb)
                        z_p, logits = proj(s_cls)
                    logits_f = logits.float()
                    proj_f = F.normalize(z_p.float(), dim=-1)
                    sup_logits = torch.cat([f[m_lab] for f in (logits_f / 0.1).chunk(2)], dim=0)
                    y_lab_b = y_b[m_lab]

                    if br == "ce_class_renamed_normU":
                        y_tgt = known_perm.to(device)[y_lab_b].repeat(2)
                    elif br == "ce_sample_shuffled_fixed_normU":
                        uqs_lab = uq_b[m_lab.cpu()].numpy()
                        sh_y = torch.tensor([uq_to_shuf[int(u)] for u in uqs_lab], dtype=torch.long, device=device)
                        y_tgt = sh_y.repeat(2)
                    elif br == "ce_random_per_step_normU":
                        y_tgt = torch.randint(0, K, (len(y_lab_b),), generator=rng_r, device=device).repeat(2)
                    else:
                        y_tgt = y_lab_b.repeat(2)

                    cls_loss = F.cross_entropy(sup_logits, y_tgt) if m_lab.any() else logits_f.new_tensor(0.0)
                    sup_p = torch.cat([f[m_lab].unsqueeze(1) for f in proj_f.chunk(2)], dim=1)
                    sup_loss = sup_con(sup_p, labels=y_lab_b) if m_lab.sum() >= 2 else logits_f.new_tensor(0.0)
                    sd_loss = cluster_crit(logits_f, logits_f.detach(), ep_idx)
                    avg_p = (logits_f / 0.1).softmax(dim=1).mean(dim=0)
                    me_max = -torch.sum(torch.log(avg_p.clamp_min(1e-12) ** (-avg_p))) + float(np.log(len(avg_p)))
                    con_l, con_y = info_nce_logits(features=proj_f, device=device)
                    con_loss = F.cross_entropy(con_l, con_y)

                    if br == "full_simgcd":
                        loss = 0.35 * (cls_loss + sup_loss) + 0.65 * (sd_loss + 2.0 * me_max + con_loss)
                    elif br == "unsup_only":
                        loss = 0.65 * (sd_loss + 2.0 * me_max + con_loss)
                    elif br.startswith("ce_"):
                        loss = cls_loss
                    elif br == "full_minus_ce":
                        loss = 0.35 * sup_loss + 0.65 * (sd_loss + 2.0 * me_max + con_loss)
                    elif br == "full_minus_supcon":
                        loss = 0.35 * cls_loss + 0.65 * (sd_loss + 2.0 * me_max + con_loss)
                    elif br == "full_minus_selfdistill":
                        loss = 0.35 * (cls_loss + sup_loss) + 0.65 * (2.0 * me_max + con_loss)
                    elif br == "full_minus_infonce":
                        loss = 0.35 * (cls_loss + sup_loss) + 0.65 * (sd_loss + 2.0 * me_max)
                    elif br == "full_minus_memax":
                        loss = 0.35 * (cls_loss + sup_loss) + 0.65 * (sd_loss + con_loss)

                    prev_p = [p.detach().float().clone() for p in get_bb_params()]
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                    with torch.no_grad():
                        cur_p = get_bb_params()
                        deltas = [p.detach().float() - pp for p, pp in zip(cur_p, prev_p)]
                        step_n = float(torch.sqrt(sum((d * d).sum() for d in deltas)).item())
                        if br == "full_simgcd":
                            full_layer_norms.append([float(d.norm().item()) for d in deltas])
                        elif br == "unsup_only":
                            unsup_step_norms.append(step_n)
                        elif br.endswith("_normU") and step_n > 1e-12:
                            sc = unsup_step_norms[st_i - 1] / step_n
                            for p, pp, d in zip(cur_p, prev_p, deltas):
                                p.copy_((pp + d * sc).to(p.dtype))

                if st_i in eval_steps:
                    disp = float((get_bb_vec() - init_vec).norm().item())
                    gm = eval_geom(extract_cls(test_fx), yt, K)
                    rows_a1.append({"seed": seed, "branch": br, "step": st_i, "l2_disp": disp, **gm})

            re = rows_a1[-1]
            print(f"  [A1 s{seed} | {br:30s}] ep15: Old={re['pur5_old']:5.2f} New={re['pur5_new']:5.2f} (N2K={re['n2k']:4.1f} N2N={re['n2n']:4.1f}) disp={re['l2_disp']:5.2f}", flush=True)

    pd.DataFrame(rows_a1).to_csv(f"{OUT_DIR}/v3_a1_fixed_and_loo.csv", index=False)

    # ==================== PART 2: A2-FIX (OFFICIAL BACON WITH REAL EMA PRIOR & CLEAN CE->CL DECOUPLE) ====================
    print("\n================ [A2-FIX] OFFICIAL BACON: REAL EMA PRIOR & CLEAN CE->CL DECOUPLE ================", flush=True)
    seed_everything(0)
    cl_b0, cl_n0 = clone_trainable_tail(bb, 11)
    init_ce_head = {k: v.detach().cpu().clone() for k, v in CosineClassifier(768, C, norm_last_layer=True).state_dict().items()}
    init_cl_head = {k: v.detach().cpu().clone() for k, v in BaConProjectionHead(768, 256).state_dict().items()}
    init_cl_blks = {k: v.detach().cpu().clone() for k, v in cl_b0.state_dict().items()}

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

    bb.load_state_dict(init_bb_state)
    _, xl0 = extract_both(lab_fx, cl_b0, cl_n0)
    _, xu0 = extract_both(du_fx, cl_b0, cl_n0)
    sowf_buf = OnlineSOWFBuffer(dim=768, mode="dual_pow", dual_beta=0.20).to(device)
    sowf_buf.refresh(xl0, yl, xu0, is_epoch0=True)

    # Reuse seed-0 cached_steps from A1 (rebuild cleanly for seed 0)
    seed_everything(0)
    sampler0 = torch.utils.data.WeightedRandomSampler(sw_list, num_samples=len(train_ds), replacement=True, generator=torch.Generator().manual_seed(0))
    tr_loader0 = DataLoader(train_ds, batch_size=128, sampler=sampler0, num_workers=4, pin_memory=True, drop_last=True)
    bb.load_state_dict(init_bb_state); bb.eval()
    steps_a2 = []
    with torch.no_grad():
        for ep in range(n_epochs):
            for si, b in enumerate(tr_loader0):
                if si >= steps_per_ep: break
                imgs = torch.cat([b[0][0], b[0][1]], dim=0).to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    fx = forward_frozen_prefix(bb, imgs, 11)
                steps_a2.append((fx.half().cpu(), b[1].long(), b[3].squeeze(-1).bool()))

    rows_a2 = []
    cl_full_norms = []
    a2_branches = [
        "bacon_full_ema_prior",
        "bacon_no_dist_reg",
        "bacon_cl_no_pseudo",        # CLEAN decouple: NO CE->CL pseudo-loss!
        "bacon_cl_frozen_ce_bug",    # Old V2 control: CL eating untrained CE logits
        "bacon_ce_only",
        "bacon_rand_layerwise",
        "bacon_swgcd_ema_prior",
    ]
    for br in a2_branches:
        bb.load_state_dict(init_bb_state)
        ce_head = CosineClassifier(768, C, norm_last_layer=True).to(device); ce_head.load_state_dict(init_ce_head)
        cl_blks, cl_nrm = clone_trainable_tail(bb, 11); cl_blks.load_state_dict(init_cl_blks)
        cl_head = BaConProjectionHead(768, 256).to(device); cl_head.load_state_dict(init_cl_head)
        opt_ce = torch.optim.SGD(get_bb_params() + list(ce_head.parameters()), lr=0.1, momentum=0.9, weight_decay=5e-5)
        opt_cl = torch.optim.SGD(list(cl_blks.parameters()) + list(cl_head.parameters()), lr=0.1, momentum=0.9, weight_decay=5e-5)
        sup_con = SupConLoss()
        dist_prior = torch.full((C,), 1.0 / C, device=device)
        rng_r = torch.Generator(device=device).manual_seed(777)

        f_ce0, f_cl0 = extract_both(test_fx, cl_blks, cl_nrm)
        g_ce0, g_cl0 = eval_geom(f_ce0, yt, K), eval_geom(f_cl0, yt, K)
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
                # REAL EMA update of dist_prior!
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
        print(f"  [A2 | {br:26s}] ep15: CL Old/New={re['cl_old']:5.2f}/{re['cl_new']:5.2f} (N2K={re['cl_n2k']:4.1f} N2N={re['cl_n2n']:4.1f}) | CE Old/New={re['ce_old']:5.2f}/{re['ce_new']:5.2f} | H(prior)={re['prior_entropy']:.2f}", flush=True)

    pd.DataFrame(rows_a2).to_csv(f"{OUT_DIR}/v3_a2_official_bacon_fixed.csv", index=False)

    # ==================== PART 3: B4 RANKING vs ENTROPY SWAP (AIRCRAFT IR10, 15 EP) ====================
    print("\n================ [B4] RANKING vs ENTROPY SWAP (AIRCRAFT IR10, 15 EP) ================", flush=True)
    air_args = argparse.Namespace(dataset_name="aircraft", imb_ratio=10, use_ssb_splits=True, prop_train_labels=0.5, interpolation=3, crop_pct=0.875, image_size=224, n_views=2, train_classes=list(range(50)), unlabeled_classes=list(range(50, 100)))
    tr_tf_a, te_tf_a = get_transform("imagenet", image_size=224, args=air_args)
    air_tr, air_te, air_du, air_lab = get_datasets("aircraft", ContrastiveLearningViewGenerator(tr_tf_a, 2), te_tf_a, air_args)
    Ka, Ca = 50, 100
    bb.load_state_dict(init_bb_state); bb.eval()
    air_te_fx, yta = cache_fx(DataLoader(air_te, batch_size=256, shuffle=False, num_workers=4, pin_memory=True))
    air_la_fx, yla = cache_fx(DataLoader(air_lab, batch_size=256, shuffle=False, num_workers=4, pin_memory=True))
    air_du_fx, _ = cache_fx(DataLoader(air_du, batch_size=256, shuffle=False, num_workers=4, pin_memory=True))

    xla0 = extract_cls(air_la_fx)
    xua0 = extract_cls(air_du_fx)
    sowf_air = OnlineSOWFBuffer(dim=768, mode="dual_pow", dual_beta=0.20).to(device)
    sowf_air.refresh(xla0, yla, xua0, is_epoch0=True)

    seed_everything(0)
    lla, lua = len(air_tr.labelled_dataset), len(air_tr.unlabelled_dataset)
    sw_a = [1.0 if i < lla else lla / lua for i in range(len(air_tr))]
    air_loader = DataLoader(air_tr, batch_size=128, sampler=torch.utils.data.WeightedRandomSampler(sw_a, num_samples=len(air_tr), replacement=True, generator=torch.Generator().manual_seed(0)), num_workers=4, pin_memory=True, drop_last=True)
    steps_b4 = []
    with torch.no_grad():
        for ep in range(15):
            for si, b in enumerate(air_loader):
                if si >= 25: break
                imgs = torch.cat([b[0][0], b[0][1]], dim=0).to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    fx = forward_frozen_prefix(bb, imgs, 11)
                steps_b4.append((fx.half().cpu(), b[1].long(), b[3].squeeze(-1).bool()))

    def swap_relational_loss(s_cls: torch.Tensor, e0_cls: torch.Tensor, mode: str, tau_s: float = 0.15, tau_t: float = 0.10):
        # Cross-view (view 1 -> view 2) relational KL with exact 4-way ranking vs probability swap!
        B2 = s_cls.shape[0]
        B = B2 // 2
        s1, s2 = F.normalize(s_cls[:B].float(), dim=-1), F.normalize(s_cls[B:].float(), dim=-1)
        r1, r2 = F.normalize(e0_cls[:B].float(), dim=-1), F.normalize(e0_cls[B:].float(), dim=-1)
        f1 = F.normalize(sowf_air.transform_tensor(e0_cls[:B].float()), dim=-1)
        f2 = F.normalize(sowf_air.transform_tensor(e0_cls[B:].float()), dim=-1)
        mask = torch.eye(B, device=s_cls.device, dtype=torch.bool)

        def _dir(sa, sb, ra, rb, fa, fb):
            log_s = (sa @ sb.T) / tau_s
            log_s = log_s.masked_fill(mask, -1e9)
            sim_raw = (ra @ rb.T) / tau_t
            sim_raw = sim_raw.masked_fill(mask, -1e9)
            sim_spec = (fa @ fb.T) / tau_t
            sim_spec = sim_spec.masked_fill(mask, -1e9)
            p_raw = F.softmax(sim_raw, dim=-1)
            p_spec = F.softmax(sim_spec, dim=-1)
            if mode == "raw_cal":
                p_t = p_raw
            elif mode == "spectral_dual_pow":
                p_t = p_spec
            elif mode == "raw_rank_spectral_probs":
                # Keep exact ranking of raw, assign sorted probability values of spectral!
                p_spec_sorted, _ = torch.sort(p_spec, dim=-1, descending=True)
                raw_order = torch.argsort(sim_raw, dim=-1, descending=True)
                p_t = torch.zeros_like(p_raw).scatter_(1, raw_order, p_spec_sorted)
            elif mode == "spectral_rank_raw_probs":
                # Keep exact ranking of spectral, assign sorted probability values of raw!
                p_raw_sorted, _ = torch.sort(p_raw, dim=-1, descending=True)
                spec_order = torch.argsort(sim_spec, dim=-1, descending=True)
                p_t = torch.zeros_like(p_spec).scatter_(1, spec_order, p_raw_sorted)
            ent = float(-(p_t * p_t.clamp_min(1e-12).log()).sum(dim=-1).mean().item())
            kl = -(p_t * F.log_softmax(log_s, dim=-1)).sum(dim=-1).mean()
            return kl, ent

        l1, e1 = _dir(s1, s2, r1, r2, f1, f2)
        l2, e2 = _dir(s2, s1, r2, r1, f2, f1)
        return 0.5 * (l1 + l2), 0.5 * (e1 + e2)

    torch.manual_seed(0)
    init_proj_a = {k: v.detach().cpu().clone() for k, v in DINOHead(768, Ca, nlayers=3).state_dict().items()}
    rows_b4 = []
    for b4_mode in ["host_no_srd", "raw_cal", "raw_rank_spectral_probs", "spectral_rank_raw_probs", "spectral_dual_pow"]:
        bb.load_state_dict(init_bb_state)
        proj = DINOHead(768, Ca, nlayers=3).to(device); proj.load_state_dict(init_proj_a)
        opt = torch.optim.SGD(get_bb_params() + list(proj.parameters()), lr=0.1, momentum=0.9, weight_decay=5e-5)
        cluster_crit = DistillLoss(warmup_teacher_temp_epochs=5, nepochs=100, ncrops=2, warmup_teacher_temp=0.07, teacher_temp=0.04)
        sup_con = SupConLoss()
        g0 = eval_geom(extract_cls(air_te_fx), yta, Ka)
        rows_b4.append({"mode": b4_mode, "step": 0, "teacher_H": 0.0, **g0})
        ents = []
        for st_i, (fx_cpu, y_b, m_lab) in enumerate(steps_b4, start=1):
            bb.train(); proj.train()
            fx = fx_cpu.to(device); y_b = y_b.to(device); m_lab = m_lab.to(device)
            ep_idx = (st_i - 1) // 25
            with torch.amp.autocast("cuda", dtype=torch.float16):
                tok = bb.norm(forward_blocks_from(fx, bb, 11))
                s_cls, _ = split_cls_patches(tok, bb)
                z_p, logits = proj(s_cls)
                with torch.no_grad():
                    e0_cls = forward_tail_cls(fx, ep0_blocks, ep0_norm, bb)
            logits_f = logits.float(); proj_f = F.normalize(z_p.float(), dim=-1)
            sup_l = torch.cat([f[m_lab] for f in (logits_f / 0.1).chunk(2)], dim=0)
            cls_loss = F.cross_entropy(sup_l, y_b[m_lab].repeat(2)) if m_lab.any() else logits_f.new_tensor(0.0)
            sup_p = torch.cat([f[m_lab].unsqueeze(1) for f in proj_f.chunk(2)], dim=1)
            sup_loss = sup_con(sup_p, labels=y_b[m_lab]) if m_lab.sum() >= 2 else logits_f.new_tensor(0.0)
            sd_loss = cluster_crit(logits_f, logits_f.detach(), ep_idx)
            avg_p = (logits_f / 0.1).softmax(dim=1).mean(dim=0)
            me_max = -torch.sum(torch.log(avg_p.clamp_min(1e-12) ** (-avg_p))) + float(np.log(len(avg_p)))
            con_l, con_y = info_nce_logits(features=proj_f, device=device)
            con_loss = F.cross_entropy(con_l, con_y)
            loss = 0.35 * (cls_loss + sup_loss) + 0.65 * (sd_loss + 2.0 * me_max + con_loss)
            if b4_mode != "host_no_srd":
                srd_l, ent = swap_relational_loss(s_cls, e0_cls, b4_mode)
                ents.append(ent)
                loss = loss + 2.0 * srd_l
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if st_i in eval_steps:
                gm = eval_geom(extract_cls(air_te_fx), yta, Ka)
                rows_b4.append({"mode": b4_mode, "step": st_i, "teacher_H": float(np.mean(ents)) if ents else 0.0, **gm})
        re = rows_b4[-1]
        print(f"  [B4 | {b4_mode:25s}] ep15: Old={re['pur5_old']:5.2f} New={re['pur5_new']:5.2f} (N2K={re['n2k']:4.1f} N2N={re['n2n']:4.1f}) H_t={re['teacher_H']:.3f}", flush=True)

    pd.DataFrame(rows_b4).to_csv(f"{OUT_DIR}/v3_b4_ranking_vs_entropy.csv", index=False)
    storage_volume.commit()
    return f"DONE: {OUT_DIR}"


@app.local_entrypoint()
def main():
    print(run_a1_a2_b4.remote())
