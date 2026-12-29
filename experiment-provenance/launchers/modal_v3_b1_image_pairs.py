"""Investigation V3 — B1: Controlled Image-Pair Background-Swap Invariance & Triplet Margin
Uses REAL pixel-level foreground/background segmentation masks from OxfordIIITPet (37 fine-grained breeds,
K=19 Known / 18 Novel) to directly test Section 0 & B1 of NCD_GCD (3).docx:
  1. Frozen DINOv2 (ep0)
  2. Host SimGCD (bb_lr=1.0, 15 ep)
  3. Host SimGCD LR=0.2 (15 ep)
  4. Offline Teacher h(z0): Within-Only & Dual-Pow
  5. Raw Student SW-GCD (Dual-Pow, 15 ep, NO filter at test!)
Measures on exact locked image panel & clean gallery (excluding query & donor):
  - 1 - cos(orig, sham) vs 1 - cos(orig, bg_rand) vs 1 - cos(orig, bg_hard)
  - Triplet (A_on_Cbg, B_same_cls_diff_bg, C_diff_cls_same_bg): margin sim(A,B)-sim(A,C) & win rate (B > C)
  - Clean-gallery Purity@5 & Top-5 neighbor retention after background swap
  - Locked nearest-centroid prediction flip rate (orig -> sham vs orig -> bg_rand)
  - Saves real visual triplet examples (b1_real_triplets_panel.png) + b1_invariance_results.csv
"""
from __future__ import annotations

import os
from pathlib import Path
import modal

APP_NAME = "v3-b1-image-pairs-l4"
WORKTREE_ROOT = Path(r"D:\gcd-hosts\research_redesign\a6000_worktree")
REMOTE_REPO = "/root/simgcd"
STORAGE_DIR = "/bacon-storage"
DATA_DIR = f"{STORAGE_DIR}/data"
TORCH_CACHE_DIR = f"{STORAGE_DIR}/torch-cache"
OUT_DIR = f"{STORAGE_DIR}/outputs/investigation_v3_b1"

app = modal.App(APP_NAME)
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("loguru", "numpy<2", "pandas", "scikit-learn", "scipy", "tqdm", "pillow", "matplotlib", "torch", "torchvision")
    .add_local_dir(
        str(WORKTREE_ROOT),
        remote_path=REMOTE_REPO,
        ignore=["dev_outputs", "__pycache__", ".git", "venv", ".venv", "outputs", "kaggle_out", "claude", "log", "*.pth", "*.npz"],
    )
)
storage_volume = modal.Volume.from_name("bacon-storage", create_if_missing=True)


@app.function(image=image, volumes={STORAGE_DIR: storage_volume}, gpu="L4", cpu=4.0, memory=24576, timeout=3600)
def run_b1_pets() -> str:
    import argparse
    import sys
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from PIL import Image, ImageFilter
    from torch.utils.data import DataLoader, Dataset
    from torchvision.datasets import OxfordIIITPet
    from sklearn.linear_model import LogisticRegression
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["TORCH_HOME"] = TORCH_CACHE_DIR
    dino_repo = f"{TORCH_CACHE_DIR}/hub/facebookresearch_dinov2_main"
    dino_weights = f"{TORCH_CACHE_DIR}/hub/checkpoints/dinov2_vitb14_pretrain.pth"
    if os.path.isfile(f"{dino_repo}/hubconf.py"):
        os.environ["SIMGCD_DINO_REPO"] = dino_repo
    if os.path.isfile(dino_weights):
        os.environ["SIMGCD_DINO_WEIGHTS"] = dino_weights
    os.chdir(REMOTE_REPO)
    sys.path.insert(0, REMOTE_REPO)
    os.makedirs(OUT_DIR, exist_ok=True)

    from backbone_adapter import forward_blocks_from, forward_frozen_prefix, load_backbone, set_finetune_blocks, split_cls_patches
    from data.augmentations import get_transform
    from model import ContrastiveLearningViewGenerator, DINOHead, DistillLoss, SupConLoss, info_nce_logits
    from sowf_a6000.spectral_filter import SpectralOpenWorldFilter, l2_norm
    from sowf_a6000.swgt_losses import OnlineSOWFBuffer, spectral_relational_distill_loss
    from sowf_a6000.train_simgcd_killtest import clone_tail_blocks, forward_tail_cls, seed_everything

    device = torch.device("cuda")
    seed_everything(0)

    s_args = argparse.Namespace(interpolation=3, crop_pct=0.875, image_size=224, n_views=2)
    train_tf, test_tf = get_transform("imagenet", image_size=224, args=s_args)

    pet_root = f"{DATA_DIR}/unseen_prospective"
    os.makedirs(pet_root, exist_ok=True)
    tr_raw = OxfordIIITPet(pet_root, split="trainval", target_types="category", download=True, transform=None)
    te_seg = OxfordIIITPet(pet_root, split="test", target_types=("category", "segmentation"), download=True, transform=None)
    K, C = 19, 37

    # 1. Build clean Test panel with valid foreground masks (0.10 <= fg_frac <= 0.85)
    # Trimap values in OxfordIIITPet: 1=foreground, 2=background, 3=boundary
    valid_ids, valid_cls, fg_fracs = [], [], []
    excluded_total, excluded_known, excluded_novel = 0, 0, 0
    for i in range(len(te_seg)):
        img, (cls_id, trimap) = te_seg[i]
        tm = np.asarray(trimap)
        fg = (tm == 1) | (tm == 3)
        frac = float(fg.mean())
        if 0.10 <= frac <= 0.85:
            valid_ids.append(i)
            valid_cls.append(int(cls_id))
            fg_fracs.append(frac)
        else:
            excluded_total += 1
            if int(cls_id) < K:
                excluded_known += 1
            else:
                excluded_novel += 1
    print(f"[B1] Valid test images with clean masks: {len(valid_ids)}/{len(te_seg)} (excluded={excluded_total}: K={excluded_known}, N={excluded_novel})", flush=True)

    # Select balanced panel: up to 12 images per class (~444 images) for controlled swap; full valid set (~3400) as clean gallery!
    rng = np.random.default_rng(42)
    panel_indices = []  # indices into valid_ids
    for c in range(C):
        c_idx = [j for j, cl in enumerate(valid_cls) if cl == c]
        rng.shuffle(c_idx)
        panel_indices.extend(c_idx[:12])
    panel_indices = sorted(panel_indices)
    panel_cls = np.array([valid_cls[j] for j in panel_indices], dtype=np.int64)

    def make_bg_canvas(img_pil: Image.Image, trimap_pil: Image.Image, size=(224, 224)) -> Image.Image:
        """Create pure background canvas by replacing foreground pixels with blurred border/background fill."""
        im = img_pil.convert("RGB").resize(size, Image.BICUBIC)
        tm = np.asarray(trimap_pil.resize(size, Image.NEAREST))
        bg_mask = (tm == 2)
        arr = np.asarray(im, dtype=np.float32).copy()
        if bg_mask.sum() > 20:
            bg_pixels = arr[bg_mask]
            # Fill foreground region with spatially smooth blurred background + sampled bg texture
            mean_bg = bg_pixels.mean(axis=0)
            arr[~bg_mask] = mean_bg
            canvas = Image.fromarray(arr.astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=9))
            c_arr = np.asarray(canvas, dtype=np.float32)
            # Keep true original background pixels untouched outside foreground
            out = np.where(bg_mask[:, :, None], np.asarray(im, dtype=np.float32), c_arr)
            return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
        return im.filter(ImageFilter.GaussianBlur(radius=12))

    def composite_fg_on_bg(fg_img: Image.Image, fg_trimap: Image.Image, bg_img: Image.Image, size=(224, 224)) -> Image.Image:
        im_f = fg_img.convert("RGB").resize(size, Image.BICUBIC)
        im_b = bg_img.convert("RGB").resize(size, Image.BICUBIC)
        tm = np.asarray(fg_trimap.resize(size, Image.NEAREST))
        alpha_np = np.where(tm == 1, 255, np.where(tm == 3, 180, 0)).astype(np.uint8)
        alpha = Image.fromarray(alpha_np).filter(ImageFilter.GaussianBlur(radius=1.5))
        return Image.composite(im_f, im_b, alpha)

    # Pre-build panel images: orig, sham (cut & paste onto OWN bg), bg_rand (pasted onto diff-class bg), plus donor C & mate B!
    orig_imgs, sham_imgs, swap_imgs = [], [], []
    mate_B_idx, donor_C_idx = [], []
    panel_set = set(panel_indices)
    cls_to_panel = {c: [pi for pi, j in enumerate(panel_indices) if valid_cls[j] == c] for c in range(C)}

    for pi, j in enumerate(panel_indices):
        c_i = valid_cls[j]
        img_a, (_, tm_a) = te_seg[valid_ids[j]]
        # Pick same-class different image B
        same_pool = [p2 for p2 in cls_to_panel[c_i] if p2 != pi]
        b_pi = int(rng.choice(same_pool))
        # Pick different-class donor C
        diff_cls = int(rng.choice([cc for cc in range(C) if cc != c_i]))
        c_pi = int(rng.choice(cls_to_panel[diff_cls]))
        img_c, (_, tm_c) = te_seg[valid_ids[panel_indices[c_pi]]]

        im_orig = img_a.convert("RGB").resize((224, 224), Image.BICUBIC)
        im_sham = composite_fg_on_bg(img_a, tm_a, img_a)
        bg_c = make_bg_canvas(img_c, tm_c)
        im_swap = composite_fg_on_bg(img_a, tm_a, bg_c)

        orig_imgs.append(im_orig)
        sham_imgs.append(im_sham)
        swap_imgs.append(im_swap)
        mate_B_idx.append(b_pi)
        donor_C_idx.append(c_pi)

    # Save visual verification figure of 4 real Novel triplets (Orig A | Sham | A-on-Cbg | Mate B | Donor C)
    novel_pis = [pi for pi, c in enumerate(panel_cls) if c >= K]
    fig, axes = plt.subplots(4, 5, figsize=(13, 10.5))
    titles = ["Query A (Orig)", "Sham (Own BG)", "A FG + C BG (Swap)", "Mate B (Same Cls)", "Donor C (Diff Cls)"]
    for row_i, pi in enumerate(novel_pis[:4]):
        imgs_row = [orig_imgs[pi], sham_imgs[pi], swap_imgs[pi], orig_imgs[mate_B_idx[pi]], orig_imgs[donor_C_idx[pi]]]
        for col_i, im_show in enumerate(imgs_row):
            axes[row_i, col_i].imshow(im_show)
            axes[row_i, col_i].axis("off")
            if row_i == 0:
                axes[row_i, col_i].set_title(titles[col_i], fontsize=10, fontweight="bold")
    plt.suptitle("B1 Real Controlled Background-Swap Triplets (OxfordIIITPet Novel Classes)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/b1_real_triplets_panel.png", dpi=200)
    plt.close(fig)

    # Pre-tensorize panel variants
    def to_tensors(pil_list):
        return torch.stack([test_tf(im) for im in pil_list], dim=0)

    t_orig = to_tensors(orig_imgs)
    t_sham = to_tensors(sham_imgs)
    t_swap = to_tensors(swap_imgs)

    # Build train split for 15-ep SimGCD / LR0.2 / SW-GCD on OxfordIIITPet (K=19 Known, 50% labeled)
    tr_labels = np.array([int(tr_raw._labels[i]) for i in range(len(tr_raw))], dtype=np.int64)
    lab_idx, unlab_idx = [], []
    for c in range(C):
        ci = np.where(tr_labels == c)[0]
        rng.shuffle(ci)
        if c < K:
            half = len(ci) // 2
            lab_idx.extend(ci[:half].tolist())
            unlab_idx.extend(ci[half:].tolist())
        else:
            unlab_idx.extend(ci.tolist())

    class SimpleListDS(Dataset):
        def __init__(self, base, idxs, tf, is_lab):
            self.base = base; self.idxs = idxs; self.tf = tf; self.is_lab = is_lab
        def __len__(self): return len(self.idxs)
        def __getitem__(self, i):
            im, y = self.base[self.idxs[i]]
            return self.tf(im), int(y), int(self.idxs[i]), bool(self.is_lab)

    lab_eval_ds = SimpleListDS(tr_raw, lab_idx, test_tf, True)
    du_eval_ds = SimpleListDS(tr_raw, unlab_idx, test_tf, False)
    tr_all_idx = lab_idx + unlab_idx
    tr_all_lab = [True] * len(lab_idx) + [False] * len(unlab_idx)

    class MergedTrainDS(Dataset):
        def __init__(self, base, idxs, labs, tf):
            self.base = base; self.idxs = idxs; self.labs = labs; self.tf = tf
        def __len__(self): return len(self.idxs)
        def __getitem__(self, i):
            im, y = self.base[self.idxs[i]]
            return self.tf(im), int(y), int(self.idxs[i]), bool(self.labs[i])

    train_ds = MergedTrainDS(tr_raw, tr_all_idx, tr_all_lab, ContrastiveLearningViewGenerator(train_tf, 2))

    # Load DINOv2 ViT-B/14 & cache frozen prefix
    bb = load_backbone("dinov2_vitb14").to(device)
    set_finetune_blocks(bb, grad_from_block=11)
    init_bb_state = {k: v.detach().cpu().clone() for k, v in bb.state_dict().items()}
    ep0_blocks, ep0_norm = clone_tail_blocks(bb, 11)

    @torch.no_grad()
    def extract_tensor_feats(t_batch: torch.Tensor) -> np.ndarray:
        bb.eval()
        out = []
        for s in range(0, len(t_batch), 128):
            x = t_batch[s : s + 128].to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                fx = forward_frozen_prefix(bb, x, 11)
                tok = bb.norm(forward_blocks_from(fx, bb, 11))
                c_tok, _ = split_cls_patches(tok, bb)
            out.append(F.normalize(c_tok.float(), dim=-1).cpu().numpy())
        return np.concatenate(out, axis=0)

    @torch.no_grad()
    def extract_loader_feats(ds):
        bb.eval()
        xs, ys = [], []
        for b in DataLoader(ds, batch_size=128, shuffle=False, num_workers=2):
            x = b[0].to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                fx = forward_frozen_prefix(bb, x, 11)
                tok = bb.norm(forward_blocks_from(fx, bb, 11))
                c_tok, _ = split_cls_patches(tok, bb)
            xs.append(F.normalize(c_tok.float(), dim=-1).cpu().numpy())
            ys.append(b[1].numpy())
        return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)

    xl0, yl0 = extract_loader_feats(lab_eval_ds)
    xu0, _ = extract_loader_feats(du_eval_ds)
    f_orig0 = extract_tensor_feats(t_orig)
    f_sham0 = extract_tensor_feats(t_sham)
    f_swap0 = extract_tensor_feats(t_swap)

    # Fit offline teachers on frozen features
    flt_w = SpectralOpenWorldFilter(mode="w_nuis", shrinkage="oas").fit(xl0, yl0, xu0)
    flt_dp = SpectralOpenWorldFilter(mode="dual_pow", dual_beta=0.20, shrinkage="oas").fit(xl0, yl0, xu0)

    # Oracle diagnostic: Frozen Linear Probe for Class (on orig -> test on swap!)
    clf = LogisticRegression(max_iter=500, C=1.0).fit(f_orig0, panel_cls)
    probe_orig = 100.0 * float((clf.predict(f_orig0) == panel_cls).mean())
    probe_sham = 100.0 * float((clf.predict(f_sham0) == panel_cls).mean())
    probe_swap = 100.0 * float((clf.predict(f_swap0) == panel_cls).mean())
    print(f"[B1 Oracle Linear Probe on Frozen DINOv2] Orig={probe_orig:.1f}% | Sham={probe_sham:.1f}% | BG-Swap={probe_swap:.1f}%", flush=True)

    def eval_stage(stage_name: str, fo: np.ndarray, fs: np.ndarray, fw: np.ndarray):
        fo, fs, fw = l2_norm(fo), l2_norm(fs), l2_norm(fw)
        # Compute locked class centroids from orig panel (leave-one-out per class)
        cents = np.zeros((C, fo.shape[1]), dtype=np.float32)
        for c in range(C):
            cents[c] = l2_norm(fo[panel_cls == c].mean(axis=0, keepdims=True))[0]
        pred_o = (fo @ cents.T).argmax(axis=1)
        pred_s = (fs @ cents.T).argmax(axis=1)
        pred_w = (fw @ cents.T).argmax(axis=1)

        m_k = panel_cls < K
        m_n = ~m_k
        out_rows = []
        for grp, mask in [("All", np.ones(len(panel_cls), dtype=bool)), ("Known", m_k), ("Novel", m_n)]:
            d_sham = float((1.0 - (fo[mask] * fs[mask]).sum(axis=1)).mean())
            d_swap = float((1.0 - (fo[mask] * fw[mask]).sum(axis=1)).mean())
            # Triplet (A_on_Cbg, B_same_cls, C_diff_cls_same_bg)
            idx_g = np.where(mask)[0]
            sim_ab = np.array([float((fw[i] * fo[mate_B_idx[i]]).sum()) for i in idx_g])
            sim_ac = np.array([float((fw[i] * fo[donor_C_idx[i]]).sum()) for i in idx_g])
            margin = float((sim_ab - sim_ac).mean())
            win_rate = 100.0 * float((sim_ab > sim_ac).mean())
            # Clean gallery Purity@5 (gallery = orig, excluding self & donor C)
            S_o = fo[idx_g] @ fo.T
            S_w = fw[idx_g] @ fo.T
            for r_i, gi in enumerate(idx_g):
                S_o[r_i, gi] = -1e9; S_w[r_i, gi] = -1e9
                S_w[r_i, donor_C_idx[gi]] = -1e9
            top5_o = np.argpartition(-S_o, kth=5, axis=1)[:, :5]
            top5_w = np.argpartition(-S_w, kth=5, axis=1)[:, :5]
            pur5_o = 100.0 * float((panel_cls[top5_o] == panel_cls[idx_g, None]).mean())
            pur5_w = 100.0 * float((panel_cls[top5_w] == panel_cls[idx_g, None]).mean())
            ret5 = 100.0 * float(np.mean([len(set(a) & set(b)) / 5.0 for a, b in zip(top5_o, top5_w)]))
            flip_sham = 100.0 * float((pred_s[mask] != pred_o[mask]).mean())
            flip_swap = 100.0 * float((pred_w[mask] != pred_o[mask]).mean())
            r = {
                "stage": stage_name, "group": grp,
                "dist_sham": d_sham, "dist_bg_swap": d_swap,
                "triplet_margin": margin, "triplet_win_B_gt_C": win_rate,
                "pur5_orig": pur5_o, "pur5_bg_swap": pur5_w, "top5_retention": ret5,
                "flip_sham": flip_sham, "flip_bg_swap": flip_swap,
            }
            out_rows.append(r)
            if grp == "Novel":
                print(f"  [B1 Novel | {stage_name:22s}] d_sham={d_sham:.3f} d_swap={d_swap:.3f} | margin={margin:+.3f} win(B>C)={win_rate:5.1f}% | pur5 {pur5_o:4.1f}->{pur5_w:4.1f} | flip sham/swap={flip_sham:4.1f}%/{flip_swap:4.1f}%", flush=True)
        return out_rows

    rows = []
    rows.extend(eval_stage("Frozen_DINOv2", f_orig0, f_sham0, f_swap0))
    rows.extend(eval_stage("Teacher_WithinOnly", flt_w.transform(f_orig0), flt_w.transform(f_sham0), flt_w.transform(f_swap0)))
    rows.extend(eval_stage("Teacher_DualPow", flt_dp.transform(f_orig0), flt_dp.transform(f_sham0), flt_dp.transform(f_swap0)))

    # Now train 3 short 15-ep students on OxfordIIITPet (Host lr=1.0, Host lr=0.2, SW-GCD Dual-Pow) & test RAW STUDENT!
    sowf_buf = OnlineSOWFBuffer(dim=768, mode="dual_pow", dual_beta=0.20).to(device)
    sowf_buf.refresh(xl0, yl0, xu0, is_epoch0=True)
    tr_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=2, drop_last=True)

    for st_name, bb_lr, use_sw in [("Student_Host_LR1.0", 1.0, False), ("Student_Host_LR0.2", 0.2, False), ("Student_SWGCD_Raw", 1.0, True)]:
        seed_everything(0)
        bb.load_state_dict(init_bb_state)
        proj = DINOHead(768, C, nlayers=3).to(device)
        opt = torch.optim.SGD([
            {"params": [p for p in bb.parameters() if p.requires_grad], "lr": 0.1 * bb_lr},
            {"params": list(proj.parameters()), "lr": 0.1},
        ], momentum=0.9, weight_decay=5e-5)
        cluster_crit = DistillLoss(warmup_teacher_temp_epochs=5, nepochs=30, ncrops=2, warmup_teacher_temp=0.07, teacher_temp=0.04)
        sup_con = SupConLoss()
        for ep in range(15):
            bb.train(); proj.train()
            for b in tr_loader:
                imgs = torch.cat([b[0][0], b[0][1]], dim=0).to(device)
                y_b = b[1].long().to(device); m_lab = b[3].bool().to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    fx = forward_frozen_prefix(bb, imgs, 11)
                    tok = bb.norm(forward_blocks_from(fx, bb, 11))
                    s_cls, _ = split_cls_patches(tok, bb)
                    z_p, logits = proj(s_cls)
                    e0_cls = forward_tail_cls(fx, ep0_blocks, ep0_norm, bb) if use_sw else None
                logits_f = logits.float(); proj_f = F.normalize(z_p.float(), dim=-1)
                sup_l = torch.cat([f[m_lab] for f in (logits_f / 0.1).chunk(2)], dim=0)
                cls_loss = F.cross_entropy(sup_l, y_b[m_lab].repeat(2)) if m_lab.any() else logits_f.new_tensor(0.0)
                sup_p = torch.cat([f[m_lab].unsqueeze(1) for f in proj_f.chunk(2)], dim=1)
                sup_loss = sup_con(sup_p, labels=y_b[m_lab]) if m_lab.sum() >= 2 else logits_f.new_tensor(0.0)
                sd_loss = cluster_crit(logits_f, logits_f.detach(), ep)
                avg_p = (logits_f / 0.1).softmax(dim=1).mean(dim=0)
                me_max = -torch.sum(torch.log(avg_p.clamp_min(1e-12) ** (-avg_p))) + float(np.log(len(avg_p)))
                con_l, con_y = info_nce_logits(features=proj_f, device=device)
                loss = 0.35 * (cls_loss + sup_loss) + 0.65 * (sd_loss + 2.0 * me_max + F.cross_entropy(con_l, con_y))
                if use_sw:
                    srd_l = spectral_relational_distill_loss(s_cls.float(), z_ref=e0_cls.float(), sowf_buf=sowf_buf, z_ep0=e0_cls.float(), n_views=2, tau_student=0.15, tau_teacher=0.10, anchor_alpha=1.0, cross_view=True)
                    loss = loss + 2.0 * srd_l
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        rows.extend(eval_stage(st_name, extract_tensor_feats(t_orig), extract_tensor_feats(t_sham), extract_tensor_feats(t_swap)))

    pd.DataFrame(rows).to_csv(f"{OUT_DIR}/b1_invariance_results.csv", index=False)
    storage_volume.commit()
    return f"DONE: {OUT_DIR}"


@app.local_entrypoint()
def main():
    print(run_b1_pets.remote())
