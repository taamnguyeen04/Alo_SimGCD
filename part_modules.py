"""ProtoTail part branch for SimGCD (ported from BaCon/model/part_modules.py).

Same math and defaults as the BaCon v1 implementation (branch prototail_v1,
commit 8fc987f): latent slots, class x slot prototype bank (EMA buffers),
class-specific gates, gate binarization loss and the tail-aware
(distribution-adaptive) capacity loss.

DESIGN (auxiliary formulation, current code):
  * Native SimGCD losses (cls CE, self-distillation, me-max, SupCon, InfoNCE)
    run on the GLOBAL logits (projector output), exactly like plain SimGCD.
  * The part branch only adds an auxiliary fused CE on labeled samples:
        fused = global + part_lambda * g_part
  * Tail-aware capacity: gate sum per class is pulled toward a target
    M_c in [1, M] that grows with the estimated class frequency pi_hat
    (compute_target_capacity / compute_dist_adaptive_gate_loss), exactly as
    in BaCon. pi_hat comes from dist_est.py (K-means cluster sizes).

Gradient channels of the auxiliary fused CE (see v7 diagnosis, P1):
  * detach_global=False (default, v1-faithful): the fused CE also trains the
    global head + backbone with extra Known-class CE ("dlogit" channel).
  * detach_patches=False (default, v1-faithful): slot gradients flow into the
    last ViT block through the patch tokens ("dpatch" channel).
  Set either flag to cut that channel (ablation / v7-style plugin).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LatentPartModule(nn.Module):
    def __init__(self, dim, num_slots=3, temperature=0.07):
        super().__init__()
        self.num_slots = num_slots
        self.dim = dim
        self.temperature = temperature
        self.queries = nn.Parameter(torch.empty(num_slots, dim))
        nn.init.orthogonal_(self.queries)

    def forward(self, patch_tokens):
        """patch_tokens: (B, N, d) -> r_norm (B, M, d), A (B, M, N)."""
        B, N, d = patch_tokens.shape
        logits = torch.einsum('md,bnd->bmn', self.queries, patch_tokens) / (
            math.sqrt(d) * self.temperature)
        A = F.softmax(logits, dim=-1)
        r = torch.einsum('bmn,bnd->bmd', A, patch_tokens)
        return F.normalize(r, dim=-1), A


class PartPrototypeBank(nn.Module):
    def __init__(self, num_classes, num_slots, dim):
        super().__init__()
        self.num_classes = num_classes
        self.num_slots = num_slots
        self.dim = dim
        proto = torch.empty(num_classes * num_slots, dim)
        nn.init.orthogonal_(proto)
        self.register_buffer('prototypes', proto.view(num_classes, num_slots, dim))
        self.gate_logits = nn.Parameter(torch.zeros(num_classes, num_slots))

    def get_gates(self):
        return torch.sigmoid(self.gate_logits)

    def get_prototypes(self):
        return F.normalize(self.prototypes, dim=-1)

    def forward(self, r_norm):
        """r_norm: (B, M, d) -> g_part (B, C), s (B, C, M), a (C, M)."""
        P = self.get_prototypes()
        a = self.get_gates()
        s = torch.einsum('bmd,cmd->bcm', r_norm, P)
        g_part = (s * a.unsqueeze(0)).sum(dim=-1) / (a.sum(dim=-1).unsqueeze(0) + 1e-6)
        return g_part, s, a

    @torch.no_grad()
    def update_ema(self, r_norm, labels, momentum=0.99):
        P = self.prototypes
        for c in torch.unique(labels):
            mask = (labels == c)
            if mask.sum() == 0:
                continue
            r_c = r_norm[mask].mean(dim=0)
            P[c] = F.normalize(momentum * P[c] + (1 - momentum) * r_c, dim=-1)
        self.prototypes.copy_(P)

    @torch.no_grad()
    def update_ema_novel(self, r_norm, pseudo_labels, w, threshold=0.7, momentum=0.99):
        P = self.prototypes
        for c in torch.unique(pseudo_labels):
            mask = (pseudo_labels == c) & (w > threshold)
            if mask.sum() == 0:
                continue
            w_c = w[mask].view(-1, 1, 1)
            r_c = (r_norm[mask] * w_c).sum(dim=0) / (w_c.sum(dim=0) + 1e-6)
            P[c] = F.normalize(momentum * P[c] + (1 - momentum) * r_c, dim=-1)
        self.prototypes.copy_(P)


def compute_gate_reg_loss(a, M_min=1.0, lambda_bound=0.05):
    """Binarize gates + keep >= M_min slots open per class (BaCon, same math)."""
    loss_bin = (a * (1 - a)).mean()
    loss_bound = F.relu(M_min - a.sum(dim=-1)).mean()
    return loss_bin + lambda_bound * loss_bound, loss_bin, loss_bound


def compute_target_capacity(pi_hat, M):
    """Tail-aware target capacity (BaCon, same math).

    pi_hat: (C,) estimated class frequencies (counts are fine: only log-ratios
    matter). Returns M_c in [1, M]: rarest class -> 1 slot, most frequent -> M.
    """
    pi_hat = pi_hat.float()
    pi_min = pi_hat.min()
    pi_max = pi_hat.max()
    if pi_max <= pi_min:
        return torch.ones_like(pi_hat) * M
    log_pi = torch.log(pi_hat + 1e-8)
    log_min = torch.log(pi_min + 1e-8)
    log_max = torch.log(pi_max + 1e-8)
    ratio = (log_pi - log_min) / (log_max - log_min + 1e-8)
    M_c = 1.0 + (M - 1.0) * ratio
    return torch.clamp(M_c, 1.0, float(M))


def compute_dist_adaptive_gate_loss(a, M_c_target):
    """MSE between per-class open-slot count and its tail-aware target."""
    return F.mse_loss(a.sum(dim=-1), M_c_target.to(a.device, a.dtype))


class PartFusedModel(nn.Module):
    """Drop-in replacement for nn.Sequential(backbone, projector).

    forward(images) -> (proj, fused_logits) with
      fused = global_logits(.detach() if detach_global) + part_lambda * g_part.
    Stashes (all from the SAME forward, read by train()/test() in the same
    iteration):
      last_global_logits : WITH grad (native SimGCD losses run on it)
      last_r_norm        : detached slots (prototype EMA, K-means eval feature)
      last_cls           : detached CLS (K-means eval feature, dist_est)
    Part queries / gates / prototypes live in state_dict(), so checkpoints
    need no format change (old ones load with strict=False).
    """

    def __init__(self, backbone, projector, part_module, part_bank, part_lambda=0.5,
                 detach_global=False, detach_patches=False):
        super().__init__()
        self.backbone = backbone
        self.projector = projector
        self.part_module = part_module
        self.part_bank = part_bank
        self.part_lambda = part_lambda
        self.detach_global = bool(detach_global)
        self.detach_patches = bool(detach_patches)
        self.last_r_norm = None
        self.last_global_logits = None
        self.last_cls = None

    def forward(self, images, frozen_tokens=None, grad_from_block=0):
        if frozen_tokens is not None:
            from backbone_adapter import forward_blocks_from, split_cls_patches
            x = forward_blocks_from(frozen_tokens, self.backbone, grad_from_block)
            x = self.backbone.norm(x)
            cls, patches = split_cls_patches(x, self.backbone)
        else:
            from backbone_adapter import forward_backbone_tokens
            cls, patches, _ = forward_backbone_tokens(self.backbone, images)
        proj, global_logits = self.projector(cls)
        r_norm, _ = self.part_module(patches.detach() if self.detach_patches else patches)
        g_part, _, _ = self.part_bank(r_norm)
        g_glob = global_logits.detach() if self.detach_global else global_logits
        fused = g_glob + self.part_lambda * g_part
        self.last_r_norm = r_norm.detach()
        self.last_global_logits = global_logits
        self.last_cls = cls.detach()
        return proj, fused
