"""Adversarial Investigation v2 — Tracks A1 & A6 on Modal L4 (tam04).

Directly addresses Critiques #1 & #6 from NCD_GCD (1).docx:
  Part A — Rigorous Gradient Replay (CIFAR-100 IR=50, SimGCD, 2 seeds x 15 epochs = 375 steps):
    - full_simgcd (records exact per-step & per-layer update norms)
    - rand_per_step (fresh random Gaussian step rescaled to exact per-step norm of full_simgcd)
    - rand_layerwise (fresh random Gaussian step rescaled per-parameter-tensor to full_simgcd)
    - unsup_only (Self-Distill + InfoNCE + Me-Max; records exact per-step norm U_t)
    - sup_only_raw (CE + SupCon)
    - sup_only_normU (CE + SupCon rescaled per-step to exact norm U_t of unsup_only!)
    - ce_only_normU (Known CE alone, rescaled to U_t)
    - supcon_only_normU (Known SupCon alone, rescaled to U_t)
    - infonce_only_normU (Unsup InfoNCE alone, rescaled to U_t)
    - selfdistill_only_normU (Self-Distill alone without Me-Max, rescaled to U_t)
    - memax_only_normU (Me-Max alone, rescaled to U_t)
    - shuffled_known_ce_normU (Known CE with permuted Known labels, rescaled to U_t!)
    - random_targets_ce_normU (CE with random 0..C-1 targets, rescaled to U_t!)
    Measures: pur5_old, pur5_new, N->K rate, N->N rate, L2 displacement at steps 0, 1, 25, 125, 375.

  Part B — Rigorous Norm-Matched & Dim-Matched Gradient Projection (15 epochs = 375 steps):
    - full_simgcd_ref (unprojected)
    - proj_sem_normmatched (top-m high-gamma subspace, RESCALED per-step to exact unprojected CLS grad norm!)
    - proj_nuis_dim_normmatched (bottom-m low-gamma subspace, SAME dim m & SAME per-step norm!)
    - proj_rand_dim_normmatched (random m-dim orthogonal subspace, SAME dim m & SAME per-step norm!)
"""
from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Dict, List

import modal

APP_NAME = "icml-adv-v2-grad-proj-l4"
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
def run_adv_grad_and_proj() -> Dict[str, str]:
    import sys
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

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
    from sowf_a6000.spectral_filter import _oas_shrinkage_alpha, l2_norm
    from sowf_a6000.train_simgcd_killtest import _build_cifar100_lt_datasets, seed_everything
    import argparse

    device = torch.device("cuda")
    s_args = argparse.Namespace(dataset_name="cifar100", imb_ratio=50, use_ssb_splits=True, prop_train_labels=0.5, interpolation=3, crop_pct=0.875, image_size=224, n_views=2)
    train_tf, test_tf = get_transform("imagenet", image_size=224, args=s_args)
    train_ds, test_ds, du_ds, lab_ds, K, C = _build_cifar100_lt_datasets(ContrastiveLearningViewGenerator(train_tf, 2), test_tf, 50)

    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)
    lab_loader = DataLoader(lab_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)
    du_loader = DataLoader(du_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)

    bb = load_backbone("dinov2_vitb14").to(device)
    set_finetune_blocks(bb, grad_from_block=11)
    init_bb_state = {k: v.detach().cpu().clone() for k, v in bb.state_dict().items()}

    # Pre-cache frozen prefix outputs for test_loader (10x faster eval!)
    @torch.no_grad()
    def cache_prefix(loader):
        bb.eval()
        xs, ys = [], []
        for b in loader:
            imgs, y = b[0].to(device, non_blocking=True), b[1]
            with torch.amp.autocast("cuda", dtype=torch.float16):
                fx = forward_frozen_prefix(bb, imgs, 11)
            xs.append(fx.half().cpu())
            ys.append(np.asarray(y.cpu() if torch.is_tensor(y) else y, dtype=np.int64).reshape(-1))
        return xs, np.concatenate(ys, axis=0)

    test_fx_list, yt = cache_prefix(test_loader)
    lab_fx_list, yl = cache_prefix(lab_loader)
    du_fx_list, _ = cache_prefix(du_loader)

    @torch.no_grad()
    def extract_from_fx(fx_list):
        bb.eval()
        out = []
        for fx in fx_list:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                tok = bb.norm(forward_blocks_from(fx.to(device), bb, 11))
                cls, _ = split_cls_patches(tok, bb)
            out.append(F.normalize(cls.float(), dim=-1).cpu().numpy())
        return np.concatenate(out, axis=0).astype(np.float32)

    def eval_geom(feats: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        xn = l2_norm(feats)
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
        return {"pur5_old": pur_old, "pur5_new": pur_new, "n2k_err": n2k, "n2n_err": n2n}

    # Fit generalized eigensystem at ep0 for Part B projection
    xl0 = extract_from_fx(lab_fx_list)
    xu0 = extract_from_fx(du_fx_list)
    D = xl0.shape[1]
    xa = np.concatenate([xl0, xu0], axis=0).astype(np.float64)
    dt = xa - xa.mean(axis=0, keepdims=True)
    st = (dt.T @ dt) / max(len(xa) - 1, 1)
    sw = np.zeros((D, D), dtype=np.float64)
    tot_w, n_eff = 0.0, 0.0
    for k in np.unique(yl):
        m = yl == k
        nk = int(m.sum())
        if nk < 2: continue
        dk = xl0[m].astype(np.float64) - xl0[m].astype(np.float64).mean(axis=0, keepdims=True)
        wk = (nk - 1.0) / ((nk - 1.0) + 5.0)
        sw += wk * ((dk.T @ dk) / float(nk - 1))
        tot_w += wk; n_eff += float(nk - 1)
    sw /= max(tot_w, 1e-12)
    rho = _oas_shrinkage_alpha(sw, n_eff=max(n_eff, 2.0))
    sw_reg = (1.0 - rho) * sw + rho * (float(np.trace(sw)) / D) * np.eye(D)
    st_reg = st + 1e-6 * (float(np.trace(st)) / D) * np.eye(D)
    ew, vw = np.linalg.eigh(sw_reg)
    sw_ih = (vw * (np.maximum(ew, 1e-12) ** -0.5)[None, :]) @ vw.T
    M = 0.5 * (sw_ih @ st_reg @ sw_ih + (sw_ih @ st_reg @ sw_ih).T)
    gamma, U_eig = np.linalg.eigh(M)
    # Construct orthonormal bases of EQUAL dimension m = 192 (top quartile vs bottom quartile vs random 192!)
    m_dim = 192
    # Map generalized eigenvectors back to raw CLS coordinates via QR orthonormalization
    Q_sem, _ = np.linalg.qr(sw_ih @ U_eig[:, -m_dim:])
    Q_nuis, _ = np.linalg.qr(sw_ih @ U_eig[:, :m_dim])
    Q_rand, _ = np.linalg.qr(np.random.default_rng(777).standard_normal((D, m_dim)))
    P_sem = torch.from_numpy((Q_sem @ Q_sem.T).astype(np.float32)).to(device)
    P_nuis = torch.from_numpy((Q_nuis @ Q_nuis.T).astype(np.float32)).to(device)
    P_rand = torch.from_numpy((Q_rand @ Q_rand.T).astype(np.float32)).to(device)

    def get_bb_params():
        return [p for p in bb.parameters() if p.requires_grad]

    def get_bb_vec():
        return torch.cat([p.detach().float().reshape(-1) for p in get_bb_params()])

    rows_a, rows_b = [], []
    eval_steps = {0, 1, 25, 125, 375}
    n_epochs = 15
    steps_per_ep = 25
    total_steps = n_epochs * steps_per_ep  # 375 steps!

    # ==================== PART A: 2 SEEDS x 13 BRANCHES ====================
    for seed in [0, 1]:
        print(f"\n========== PART A (Seed {seed}, 15 epochs = 375 steps) ==========", flush=True)
        seed_everything(seed)
        label_len, unlab_len = len(train_ds.labelled_dataset), len(train_ds.unlabelled_dataset)
        sw_list = [1.0 if i < label_len else label_len / unlab_len for i in range(len(train_ds))]
        gen = torch.Generator().manual_seed(seed)
        sampler = torch.utils.data.WeightedRandomSampler(sw_list, num_samples=len(train_ds), replacement=True, generator=gen)
        tr_loader = DataLoader(train_ds, batch_size=128, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)

        # Pre-cache frozen_x for exact 375 minibatches (locked across ALL branches!)
        bb.load_state_dict(init_bb_state)
        bb.eval()
        cached_steps = []
        with torch.no_grad():
            for ep in range(n_epochs):
                for si, b in enumerate(tr_loader):
                    if si >= steps_per_ep: break
                    imgs = torch.cat([b[0][0], b[0][1]], dim=0).to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        fx = forward_frozen_prefix(bb, imgs, 11)
                    cached_steps.append((fx.half().cpu(), b[1].long(), b[3].squeeze(-1).bool()))
        # Fixed shuffled Known label map & random targets for controls
        rng_lbl = np.random.default_rng(1000 + seed)
        known_perm = torch.from_numpy(rng_lbl.permutation(K)).long()

        torch.manual_seed(100 + seed)
        init_proj = {k: v.detach().cpu().clone() for k, v in DINOHead(768, C, nlayers=3).state_dict().items()}
        init_vec = get_bb_vec().clone()

        full_step_norms, full_layer_norms, unsup_step_norms = [], [], []

        branches_a = [
            "full_simgcd", "unsup_only", "rand_per_step", "rand_layerwise",
            "sup_only_raw", "sup_only_normU", "ce_only_normU", "supcon_only_normU",
            "infonce_only_normU", "selfdistill_only_normU", "memax_only_normU",
            "shuffled_known_ce_normU", "random_targets_ce_normU",
        ]
        for br in branches_a:
            bb.load_state_dict(init_bb_state)
            proj = DINOHead(768, C, nlayers=3).to(device)
            proj.load_state_dict(init_proj)
            opt = torch.optim.SGD(get_bb_params() + list(proj.parameters()), lr=0.1, momentum=0.9, weight_decay=5e-5)
            cluster_crit = DistillLoss(warmup_teacher_temp_epochs=5, nepochs=100, ncrops=2, warmup_teacher_temp=0.07, teacher_temp=0.04)
            sup_con = SupConLoss()
            rng_r = torch.Generator(device=device).manual_seed(5000 + seed)

            g0 = eval_geom(extract_from_fx(test_fx_list), yt)
            rows_a.append({"seed": seed, "branch": br, "step": 0, "l2_disp": 0.0, **g0})

            for st_i, (fx_cpu, y_b, m_lab) in enumerate(cached_steps, start=1):
                bb.train(); proj.train()
                if br in ("rand_per_step", "rand_layerwise"):
                    with torch.no_grad():
                        params = get_bb_params()
                        if br == "rand_per_step":
                            vecs = [torch.randn(p.shape, generator=rng_r, device=device, dtype=torch.float32) for p in params]
                            tot_n = torch.sqrt(sum((v * v).sum() for v in vecs)).clamp_min(1e-12)
                            sc = full_step_norms[st_i - 1] / tot_n
                            for p, v in zip(params, vecs):
                                p.add_((v * sc).to(p.dtype))
                        else:
                            for li, p in enumerate(params):
                                v = torch.randn(p.shape, generator=rng_r, device=device, dtype=torch.float32)
                                vn = v.norm().clamp_min(1e-12)
                                p.add_((v * (full_layer_norms[st_i - 1][li] / vn)).to(p.dtype))
                else:
                    fx = fx_cpu.to(device)
                    y_b = y_b.to(device)
                    m_lab = m_lab.to(device)
                    ep_idx = (st_i - 1) // steps_per_ep

                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        tok = bb.norm(forward_blocks_from(fx, bb, 11))
                        s_cls, _ = split_cls_patches(tok, bb)
                        z_p, logits = proj(s_cls)

                    logits_f = logits.float()
                    proj_f = F.normalize(z_p.float(), dim=-1)
                    sup_logits = torch.cat([f[m_lab] for f in (logits_f / 0.1).chunk(2)], dim=0)
                    y_lab_b = y_b[m_lab]
                    if br == "shuffled_known_ce_normU":
                        y_tgt = known_perm.to(device)[y_lab_b].repeat(2)
                    elif br == "random_targets_ce_normU":
                        y_tgt = torch.randint(0, C, (len(y_lab_b),), generator=rng_r, device=device).repeat(2)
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
                    elif br in ("sup_only_raw", "sup_only_normU"):
                        loss = 0.35 * (cls_loss + sup_loss)
                    elif br in ("ce_only_normU", "shuffled_known_ce_normU", "random_targets_ce_normU"):
                        loss = cls_loss
                    elif br == "supcon_only_normU":
                        loss = sup_loss
                    elif br == "infonce_only_normU":
                        loss = con_loss
                    elif br == "selfdistill_only_normU":
                        loss = sd_loss
                    elif br == "memax_only_normU":
                        loss = me_max

                    prev_params = [p.detach().float().clone() for p in get_bb_params()]
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()

                    with torch.no_grad():
                        cur_params = get_bb_params()
                        deltas = [p.detach().float() - pp for p, pp in zip(cur_params, prev_params)]
                        step_n = float(torch.sqrt(sum((d * d).sum() for d in deltas)).item())
                        if br == "full_simgcd":
                            full_step_norms.append(step_n)
                            full_layer_norms.append([float(d.norm().item()) for d in deltas])
                        elif br == "unsup_only":
                            unsup_step_norms.append(step_n)
                        elif br.endswith("_normU") and step_n > 1e-12:
                            # Rescale backbone parameter step to EXACT per-step norm of unsup_only!
                            sc = unsup_step_norms[st_i - 1] / step_n
                            for p, pp, d in zip(cur_params, prev_params, deltas):
                                p.copy_((pp + d * sc).to(p.dtype))

                if st_i in eval_steps:
                    disp = float((get_bb_vec() - init_vec).norm().item())
                    gm = eval_geom(extract_from_fx(test_fx_list), yt)
                    rows_a.append({"seed": seed, "branch": br, "step": st_i, "l2_disp": disp, **gm})

            r_end = rows_a[-1]
            print(f"  [s{seed} | {br:24s}] ep15: Old={r_end['pur5_old']:5.2f} New={r_end['pur5_new']:5.2f} (N2K={r_end['n2k_err']:4.1f} N2N={r_end['n2n_err']:4.1f}) disp={r_end['l2_disp']:5.2f}", flush=True)

        # ==================== PART B: NORM- & DIM-MATCHED PROJECTION (Seed 0 & 1, 15 ep) ====================
        print(f"\n========== PART B: Norm- & Dim-Matched Projection (Seed {seed}, m={m_dim}) ==========", flush=True)
        for p_br, P_mat in [
            ("full_simgcd_ref", None),
            ("proj_sem_normmatched", P_sem),
            ("proj_nuis_dim_normmatched", P_nuis),
            ("proj_rand_dim_normmatched", P_rand),
        ]:
            bb.load_state_dict(init_bb_state)
            proj = DINOHead(768, C, nlayers=3).to(device)
            proj.load_state_dict(init_proj)
            opt = torch.optim.SGD(get_bb_params() + list(proj.parameters()), lr=0.1, momentum=0.9, weight_decay=5e-5)
            cluster_crit = DistillLoss(warmup_teacher_temp_epochs=5, nepochs=100, ncrops=2, warmup_teacher_temp=0.07, teacher_temp=0.04)
            sup_con = SupConLoss()

            g0 = eval_geom(extract_from_fx(test_fx_list), yt)
            rows_b.append({"seed": seed, "branch": p_br, "step": 0, "l2_disp": 0.0, **g0})

            for st_i, (fx_cpu, y_b, m_lab) in enumerate(cached_steps, start=1):
                bb.train(); proj.train()
                fx = fx_cpu.to(device); y_b = y_b.to(device); m_lab = m_lab.to(device)
                ep_idx = (st_i - 1) // steps_per_ep

                with torch.amp.autocast("cuda", dtype=torch.float16):
                    tok = bb.norm(forward_blocks_from(fx, bb, 11))
                    s_cls, _ = split_cls_patches(tok, bb)
                s_cls_f = s_cls.float()
                if P_mat is not None:
                    def _hook(grad, Pm=P_mat):
                        g_orig_norm = grad.norm().clamp_min(1e-12)
                        g_proj = grad @ Pm
                        g_proj_norm = g_proj.norm().clamp_min(1e-12)
                        # EXACT per-step norm match!
                        return g_proj * (g_orig_norm / g_proj_norm)
                    s_cls_f.register_hook(_hook)

                z_p, logits = proj(s_cls_f)
                logits_f = logits.float()
                proj_f = F.normalize(z_p.float(), dim=-1)
                sup_logits = torch.cat([f[m_lab] for f in (logits_f / 0.1).chunk(2)], dim=0)
                cls_loss = F.cross_entropy(sup_logits, y_b[m_lab].repeat(2)) if m_lab.any() else logits_f.new_tensor(0.0)
                sup_p = torch.cat([f[m_lab].unsqueeze(1) for f in proj_f.chunk(2)], dim=1)
                sup_loss = sup_con(sup_p, labels=y_b[m_lab]) if m_lab.sum() >= 2 else logits_f.new_tensor(0.0)
                sd_loss = cluster_crit(logits_f, logits_f.detach(), ep_idx)
                avg_p = (logits_f / 0.1).softmax(dim=1).mean(dim=0)
                me_max = -torch.sum(torch.log(avg_p.clamp_min(1e-12) ** (-avg_p))) + float(np.log(len(avg_p)))
                con_l, con_y = info_nce_logits(features=proj_f, device=device)
                con_loss = F.cross_entropy(con_l, con_y)
                loss = 0.35 * (cls_loss + sup_loss) + 0.65 * (sd_loss + 2.0 * me_max + con_loss)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

                if st_i in eval_steps:
                    disp = float((get_bb_vec() - init_vec).norm().item())
                    gm = eval_geom(extract_from_fx(test_fx_list), yt)
                    rows_b.append({"seed": seed, "branch": p_br, "step": st_i, "l2_disp": disp, **gm})

            r_end = rows_b[-1]
            print(f"  [s{seed} | {p_br:26s}] ep15: Old={r_end['pur5_old']:5.2f} New={r_end['pur5_new']:5.2f} (N2K={r_end['n2k_err']:4.1f} N2N={r_end['n2n_err']:4.1f}) disp={r_end['l2_disp']:5.2f}", flush=True)

    df_a = pd.DataFrame(rows_a)
    df_b = pd.DataFrame(rows_b)
    df_a.to_csv(f"{OUT_ROOT}/a1_rigorous_gradient_replay.csv", index=False)
    df_b.to_csv(f"{OUT_ROOT}/a6_norm_dim_matched_proj.csv", index=False)
    storage_volume.commit()
    return {"a1": df_a.to_csv(index=False), "a6": df_b.to_csv(index=False)}


@app.local_entrypoint()
def main() -> None:
    out_local = Path(r"D:\gcd-hosts\icml_investigation_20261228\adversarial_v2\results")
    out_local.mkdir(parents=True, exist_ok=True)
    res = run_adv_grad_and_proj.remote()
    (out_local / "a1_rigorous_gradient_replay.csv").write_text(res["a1"], encoding="utf-8")
    (out_local / "a6_norm_dim_matched_proj.csv").write_text(res["a6"], encoding="utf-8")
    print("[SAVED A1 & A6 CSVs LOCALLY!]", flush=True)
