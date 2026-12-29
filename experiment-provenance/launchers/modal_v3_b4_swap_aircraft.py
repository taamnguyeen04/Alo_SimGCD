"""Investigation V3 — Standalone B4-Swap (Ranking vs Distribution Sharpness/Entropy) on Aircraft IR10 (SimGCD, 15 ep = 375 steps).
Uses exact `train_simgcd_killtest` Aircraft dataset builder (`build_datasets` or `get_datasets` dict keys).
"""
from __future__ import annotations

import os
from pathlib import Path
import modal

APP_NAME = "v3-b4-swap-aircraft-l4"
WORKTREE_ROOT = Path(r"D:\gcd-hosts\research_redesign\a6000_worktree")
REMOTE_REPO = "/root/simgcd"
STORAGE_DIR = "/bacon-storage"
DATA_DIR = f"{STORAGE_DIR}/data"
TORCH_CACHE_DIR = f"{STORAGE_DIR}/torch-cache"
OUT_DIR = f"{STORAGE_DIR}/outputs/investigation_v3_b4"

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
def run_b4_swap() -> str:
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
    os.environ["SIMGCD_AIRCRAFT_ROOT"] = (
        f"{DATA_DIR}/aircraft/fgvc-aircraft-2013b"
        if os.path.isdir(f"{DATA_DIR}/aircraft/fgvc-aircraft-2013b/data/images")
        else f"{DATA_DIR}/aircraft"
    )
    os.chdir(REMOTE_REPO)
    sys.path.insert(0, REMOTE_REPO)
    os.makedirs(OUT_DIR, exist_ok=True)

    from backbone_adapter import forward_blocks_from, forward_frozen_prefix, load_backbone, set_finetune_blocks, split_cls_patches
    from data.augmentations import get_transform
    from data.get_datasets import get_datasets
    from model import ContrastiveLearningViewGenerator, DINOHead, DistillLoss, SupConLoss, info_nce_logits
    from sowf_a6000.spectral_filter import l2_norm
    from sowf_a6000.swgt_losses import OnlineSOWFBuffer
    from sowf_a6000.train_simgcd_killtest import clone_tail_blocks, forward_tail_cls, seed_everything

    device = torch.device("cuda")
    seed_everything(0)

    air_args = argparse.Namespace(
        dataset_name="aircraft", imb_ratio=10, use_ssb_splits=True, prop_train_labels=0.5,
        interpolation=3, crop_pct=0.875, image_size=224, n_views=2,
        train_classes=list(range(50)), unlabeled_classes=list(range(50, 100)),
        lt_split_dir="data_uq_idxs_bacon/aircraft_ssb_k50_imb10",
    )
    tr_tf_a, te_tf_a = get_transform("imagenet", image_size=224, args=air_args)
    air_tr, air_te, air_du, air_lab = get_datasets("aircraft", ContrastiveLearningViewGenerator(tr_tf_a, 2), te_tf_a, air_args)
    # Note: get_datasets returns (train_dataset, test_dataset, unlabelled_train_examples_test, datasets_dict)!
    air_lab_ds = air_lab["train_labelled"] if isinstance(air_lab, dict) else air_lab
    air_lab_ds.transform = te_tf_a
    Ka, Ca = 50, 100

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

    air_te_fx, yta = cache_fx(DataLoader(air_te, batch_size=256, shuffle=False, num_workers=4, pin_memory=True))
    air_la_fx, yla = cache_fx(DataLoader(air_lab_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True))
    air_du_fx, _ = cache_fx(DataLoader(air_du, batch_size=256, shuffle=False, num_workers=4, pin_memory=True))

    xla0 = extract_cls(air_la_fx)
    xua0 = extract_cls(air_du_fx)
    sowf_air = OnlineSOWFBuffer(dim=768, mode="dual_pow", dual_beta=0.20).to(device)
    sowf_air.refresh(xla0, yla, xua0, is_epoch0=True)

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
        B = s_cls.shape[0] // 2
        s1, s2 = F.normalize(s_cls[:B].float(), dim=-1), F.normalize(s_cls[B:].float(), dim=-1)
        r1, r2 = F.normalize(e0_cls[:B].float(), dim=-1), F.normalize(e0_cls[B:].float(), dim=-1)
        f1 = F.normalize((r1 - sowf_air.mu_ep0) @ sowf_air.T_ep0, dim=-1)
        f2 = F.normalize((r2 - sowf_air.mu_ep0) @ sowf_air.T_ep0, dim=-1)
        mask = torch.eye(B, device=s_cls.device, dtype=torch.bool)

        def _dir(sa, sb, ra, rb, fa, fb):
            log_s = ((sa @ sb.T) / tau_s).masked_fill(mask, -1e9)
            sim_raw = ((ra @ rb.T) / tau_t).masked_fill(mask, -1e9)
            sim_spec = ((fa @ fb.T) / tau_t).masked_fill(mask, -1e9)
            p_raw = F.softmax(sim_raw, dim=-1)
            p_spec = F.softmax(sim_spec, dim=-1)
            if mode == "raw_cal":
                p_t = p_raw
            elif mode == "spectral_dual_pow":
                p_t = p_spec
            elif mode == "raw_rank_spectral_probs":
                p_spec_sorted, _ = torch.sort(p_spec, dim=-1, descending=True)
                raw_order = torch.argsort(sim_raw, dim=-1, descending=True)
                p_t = torch.zeros_like(p_raw).scatter_(1, raw_order, p_spec_sorted)
            elif mode == "spectral_rank_raw_probs":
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
    eval_steps = {0, 25, 125, 375}
    for b4_mode in ["host_no_srd", "raw_cal", "raw_rank_spectral_probs", "spectral_rank_raw_probs", "spectral_dual_pow"]:
        bb.load_state_dict(init_bb_state)
        proj = DINOHead(768, Ca, nlayers=3).to(device); proj.load_state_dict(init_proj_a)
        opt = torch.optim.SGD([p for p in bb.parameters() if p.requires_grad] + list(proj.parameters()), lr=0.1, momentum=0.9, weight_decay=5e-5)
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
        print(f"  [B4-SWAP | {b4_mode:25s}] ep15: Old={re['pur5_old']:5.2f} New={re['pur5_new']:5.2f} (N2K={re['n2k']:4.1f} N2N={re['n2n']:4.1f}) H_t={re['teacher_H']:.3f}", flush=True)

    pd.DataFrame(rows_b4).to_csv(f"{OUT_DIR}/v3_b4_ranking_vs_entropy.csv", index=False)
    storage_volume.commit()
    return f"DONE: {OUT_DIR}/v3_b4_ranking_vs_entropy.csv"


@app.local_entrypoint()
def main():
    print(run_b4_swap.remote())
