"""Core PyTorch modules for Online PLDA / Spectral Open-World Guided Training (SW-GCD).

100% OS-agnostic (zero hardcoded Windows paths).
Zero-leakage invariant: OnlineSOWFBuffer.refresh() accepts ONLY (x_lab, y_lab, x_du).
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sowf_a6000.spectral_filter import SpectralOpenWorldFilter


class OnlineSOWFBuffer(nn.Module):
    """Stores detached (mu, T) linear PLDA/Wiener transforms on GPU (both online T_t and epoch-0 anchor T_0)."""

    def __init__(
        self,
        dim: int = 768,
        mode: str = "dual_pow",
        shrinkage: str = "oas",
        dual_beta: float = 0.20,
        kappa_spec: float = 12.0,
        gamma_floor: float = 1.0,
        eb_m: float = 5.0,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.mode = mode
        self.shrinkage = shrinkage
        self.dual_beta = float(dual_beta)
        self.kappa_spec = float(kappa_spec)
        self.gamma_floor = float(gamma_floor)
        self.eb_m = float(eb_m)

        self.register_buffer("mu_cur", torch.zeros(1, dim, dtype=torch.float32))
        self.register_buffer("T_cur", torch.eye(dim, dtype=torch.float32))
        self.register_buffer("mu_ep0", torch.zeros(1, dim, dtype=torch.float32))
        self.register_buffer("T_ep0", torch.eye(dim, dtype=torch.float32))
        self.has_cur = False
        self.has_ep0 = False
        self.last_stats: Dict[str, float] = {}

    @torch.no_grad()
    def refresh(
        self,
        x_lab: np.ndarray,
        y_lab: np.ndarray,
        x_du: np.ndarray,
        is_epoch0: bool = False,
    ) -> Dict[str, float]:
        sowf = SpectralOpenWorldFilter(
            mode=self.mode,
            shrinkage=self.shrinkage,
            gamma_floor=self.gamma_floor,
            kappa_spec=self.kappa_spec,
            dual_beta=self.dual_beta,
            eb_m=self.eb_m,
            class_balanced_w=True,
        )
        tr = sowf.fit(x_lab, y_lab, x_du)
        dev = self.T_cur.device
        mu_t = torch.as_tensor(tr.mu, dtype=torch.float32, device=dev)
        T_t = torch.as_tensor(tr.T, dtype=torch.float32, device=dev)
        self.mu_cur.copy_(mu_t)
        self.T_cur.copy_(T_t)
        self.has_cur = True
        if is_epoch0 or not self.has_ep0:
            self.mu_ep0.copy_(mu_t)
            self.T_ep0.copy_(T_t)
            self.has_ep0 = True
        self.last_stats = dict(tr.stats)
        return self.last_stats

    def project_cur(self, z: torch.Tensor) -> torch.Tensor:
        zn = F.normalize(z.float(), dim=-1)
        out = (zn - self.mu_cur) @ self.T_cur
        return F.normalize(out, dim=-1)

    def project_ep0(self, z0: torch.Tensor) -> torch.Tensor:
        zn = F.normalize(z0.float(), dim=-1)
        out = (zn - self.mu_ep0) @ self.T_ep0
        return F.normalize(out, dim=-1)


def spectral_relational_distill_loss(
    z_cur: torch.Tensor,
    z_ref: torch.Tensor,
    sowf_buf: OnlineSOWFBuffer,
    z_ep0: Optional[torch.Tensor] = None,
    *,
    n_views: int = 2,
    tau_student: float = 0.15,
    tau_teacher: float = 0.10,
    anchor_alpha: float = 0.35,
    cross_view: bool = True,
) -> torch.Tensor:
    """Anchored Relational Distillation (L_SRD). When sowf_buf.mode == 'raw', T_cur = T_ep0 = I (pure NO-PLDA control)."""
    if not sowf_buf.has_cur:
        return z_cur.new_tensor(0.0)

    z_n = F.normalize(z_cur.float(), dim=-1)
    chunks_s = z_n.chunk(n_views, dim=0)

    with torch.no_grad():
        zt_cur = sowf_buf.project_cur(z_ref.detach())
        chunks_tc = zt_cur.chunk(n_views, dim=0)
        if z_ep0 is not None and sowf_buf.has_ep0 and anchor_alpha > 0.0:
            zt_0 = sowf_buf.project_ep0(z_ep0.detach())
            chunks_t0 = zt_0.chunk(n_views, dim=0)
        else:
            chunks_t0 = None

    total_loss = z_n.new_tensor(0.0)
    n_terms = 0
    B = chunks_s[0].shape[0]
    if B <= 2:
        return total_loss

    eye_mask = torch.eye(B, dtype=torch.bool, device=z_n.device)
    for v in range(n_views):
        zs_a = chunks_s[v]
        zs_b = chunks_s[(v + 1) % n_views] if (cross_view and n_views >= 2) else chunks_s[v]
        sim_s = (zs_a @ zs_b.T) / tau_student

        with torch.no_grad():
            tc_a = chunks_tc[v]
            tc_b = chunks_tc[(v + 1) % n_views] if (cross_view and n_views >= 2) else chunks_tc[v]
            sim_t = tc_a @ tc_b.T
            if chunks_t0 is not None:
                t0_a = chunks_t0[v]
                t0_b = chunks_t0[(v + 1) % n_views] if (cross_view and n_views >= 2) else chunks_t0[v]
                sim_t = (1.0 - anchor_alpha) * sim_t + anchor_alpha * (t0_a @ t0_b.T)
            sim_t = sim_t / tau_teacher

        sim_s = sim_s.masked_fill(eye_mask, -1e9)
        sim_t = sim_t.masked_fill(eye_mask, -1e9)
        p_t = F.softmax(sim_t, dim=-1)
        log_p_s = F.log_softmax(sim_s, dim=-1)
        total_loss = total_loss + F.kl_div(log_p_s, p_t, reduction="batchmean")
        n_terms += 1

    return total_loss / max(n_terms, 1)


def train_closed_set_teacher(
    backbone: nn.Module,
    lab_train_ds,
    num_known: int,
    grad_from_block: int,
    *,
    epochs: int = 20,
    lr: float = 0.05,
    batch_size: int = 128,
    num_workers: int = 2,
    device: torch.device,
) -> tuple[nn.ModuleList, nn.Module, torch.Tensor]:
    """CloSeR (ECCV 2026) Stage-1 Closed-Set Transfer Teacher trained strictly on D_L.

    Keeps the foundation prefix (0..grad_from_block-1) frozen and adapts only a cloned
    tail block + Known cosine prototypes on labeled data D_L via supervised CE.
    Returns frozen (teacher_blocks, teacher_norm, teacher_protos[K, D]).
    """
    from copy import deepcopy
    from torch.utils.data import DataLoader
    from backbone_adapter import forward_frozen_prefix, iter_blocks, split_cls_patches

    t_blocks = nn.ModuleList([deepcopy(blk) for i, blk in enumerate(iter_blocks(backbone)) if i >= grad_from_block]).to(device)
    t_norm = deepcopy(backbone.norm).to(device)
    for p in t_blocks.parameters():
        p.requires_grad = True
    for p in t_norm.parameters():
        p.requires_grad = False
    t_norm.eval()

    proto_head = nn.Linear(768, int(num_known), bias=False).to(device)
    loader = DataLoader(
        lab_train_ds, batch_size=min(batch_size, max(8, len(lab_train_ds))),
        shuffle=True, num_workers=num_workers, drop_last=False,
        pin_memory=(device.type == "cuda"), persistent_workers=(num_workers > 0),
    )

    # Warm-start prototypes with frozen D_L class centroids for stable fast convergence
    with torch.no_grad():
        sums = torch.zeros(int(num_known), 768, device=device)
        cnts = torch.zeros(int(num_known), 1, device=device)
        for batch in loader:
            imgs = batch[0][0] if isinstance(batch[0], (list, tuple)) else batch[0]
            lbls = batch[1].to(device, non_blocking=True).long()
            imgs = imgs.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                fx = forward_frozen_prefix(backbone, imgs, grad_from_block)
                out = fx
                for blk in t_blocks:
                    out = blk(out)
                cls, _ = split_cls_patches(t_norm(out), backbone)
            z = F.normalize(cls.float(), dim=-1)
            sums.index_add_(0, lbls, z)
            cnts.index_add_(0, lbls, torch.ones((len(lbls), 1), device=device))
        proto_init = F.normalize(sums / cnts.clamp_min(1.0), dim=-1)
        proto_head.weight.copy_(proto_init)

    opt = torch.optim.AdamW(
        [
            {"params": list(t_blocks.parameters()), "lr": 5e-4, "weight_decay": 1e-2},
            {"params": list(proto_head.parameters()), "lr": 5e-3, "weight_decay": 1e-4},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(int(epochs), 1), eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    t_blocks.train()
    proto_head.train()
    for ep in range(int(epochs)):
        tot_loss, n_b, n_ok, n_all = 0.0, 0, 0, 0
        for batch in loader:
            imgs = batch[0][0] if isinstance(batch[0], (list, tuple)) else batch[0]
            lbls = batch[1].to(device, non_blocking=True).long()
            imgs = imgs.to(device, non_blocking=True)
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    fx = forward_frozen_prefix(backbone, imgs, grad_from_block)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                out = fx
                for blk in t_blocks:
                    out = blk(out)
                cls, _ = split_cls_patches(t_norm(out), backbone)
            z = F.normalize(cls.float(), dim=-1)
            w = F.normalize(proto_head.weight.float(), dim=-1)
            logits = (z @ w.T) / 0.07
            loss = F.cross_entropy(logits, lbls)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot_loss += float(loss.item()); n_b += 1
            n_ok += int((logits.argmax(dim=1) == lbls).sum().item()); n_all += len(lbls)
        sched.step()
        if ep in (0, int(epochs) - 1):
            print(f"  [CloSeR Stage-1 Teacher] ep {ep+1:02d}/{epochs} | loss={tot_loss/max(n_b,1):.3f} | D_L acc={100.0*n_ok/max(n_all,1):.1f}%", flush=True)

    t_blocks.eval()
    for p in t_blocks.parameters():
        p.requires_grad = False
    teacher_protos = F.normalize(proto_head.weight.detach().float(), dim=-1)
    return t_blocks, t_norm, teacher_protos


def closer_urd_loss(
    z_student: torch.Tensor,
    z_teacher: torch.Tensor,
    teacher_protos: torch.Tensor,
    *,
    n_views: int = 2,
    tau_student: float = 0.15,
    tau_teacher: float = 0.10,
    global_weight: float = 0.5,
) -> torch.Tensor:
    """CloSeR (ECCV 2026) Stage-2 Unified Relational Distillation (URD):
      - Local sample-to-sample relational KL (cross-view)
      - Global sample-to-prototype relational KL over K closed-set Known prototypes
    """
    zs = F.normalize(z_student.float(), dim=-1)
    zt = F.normalize(z_teacher.detach().float(), dim=-1)
    P = teacher_protos.detach().float()

    # Global sample-to-prototype relational KL
    g_s = (zs @ P.T) / tau_student
    g_t = (zt @ P.T) / tau_teacher
    loss_global = F.kl_div(F.log_softmax(g_s, dim=-1), F.softmax(g_t, dim=-1), reduction="batchmean")

    # Local cross-view sample-to-sample relational KL
    cs = zs.chunk(n_views, dim=0)
    ct = zt.chunk(n_views, dim=0)
    B = cs[0].shape[0]
    if B <= 2:
        return loss_global
    eye = torch.eye(B, dtype=torch.bool, device=zs.device)
    loss_local = zs.new_tensor(0.0)
    for v in range(n_views):
        v2 = (v + 1) % n_views
        sim_s = ((cs[v] @ cs[v2].T) / tau_student).masked_fill(eye, -1e9)
        sim_t = ((ct[v] @ ct[v2].T) / tau_teacher).masked_fill(eye, -1e9)
        loss_local = loss_local + F.kl_div(F.log_softmax(sim_s, dim=-1), F.softmax(sim_t, dim=-1), reduction="batchmean")
    loss_local = loss_local / float(n_views)
    return (1.0 - global_weight) * loss_local + global_weight * loss_global
