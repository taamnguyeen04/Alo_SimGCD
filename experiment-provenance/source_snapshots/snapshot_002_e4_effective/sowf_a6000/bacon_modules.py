"""Self-contained verbatim port of BaCon (NeurIPS 2023) model heads and long-tailed losses."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from sowf_a6000.eval_suite import run_greedy_kmeans_gpu


class CosineClassifier(nn.Module):
    def __init__(self, feature_dim: int, num_classes: int, *, norm_last_layer: bool = True) -> None:
        super().__init__()
        self.last_layer = nn.utils.weight_norm(nn.Linear(feature_dim, num_classes, bias=False))
        self.last_layer.weight_g.data.fill_(1)
        if norm_last_layer:
            self.last_layer.weight_g.requires_grad = False

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.last_layer(F.normalize(features, dim=-1, p=2))


class BaConProjectionHead(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        *,
        num_layers: int = 3,
        hidden_dim: int = 2048,
        bottleneck_dim: int = 256,
        use_bn: bool = False,
        norm_last_layer: bool = True,
    ) -> None:
        super().__init__()
        layer_count = max(num_layers, 1)
        if layer_count == 1:
            layers: list[nn.Module] = [nn.Linear(in_dim, bottleneck_dim)]
        else:
            layers = [nn.Linear(in_dim, hidden_dim)]
            if use_bn:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.GELU())
            for _ in range(layer_count - 2):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                if use_bn:
                    layers.append(nn.BatchNorm1d(hidden_dim))
                layers.append(nn.GELU())
            layers.append(nn.Linear(hidden_dim, bottleneck_dim))
        self.mlp = nn.Sequential(*layers)
        self.mlp.apply(self._initialize)
        self.last_layer = nn.utils.weight_norm(nn.Linear(bottleneck_dim, out_dim, bias=False))
        self.last_layer.weight_g.data.fill_(1)
        if norm_last_layer:
            self.last_layer.weight_g.requires_grad = False

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        projected = F.normalize(self.mlp(features), dim=-1, p=2)
        return self.last_layer(projected)


class SemiConLoss(nn.Module):
    def __init__(self, temperature: float = 0.07, base_temperature: float = 0.07) -> None:
        super().__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature

    def forward(self, features: torch.Tensor, soft_mask: torch.Tensor) -> torch.Tensor:
        batch_size, view_count = features.shape[:2]
        contrast_features = torch.cat(features.unbind(dim=1), dim=0)
        logits = contrast_features @ contrast_features.T / self.temperature
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()
        if soft_mask.shape[0] != logits.shape[0]:
            soft_mask = soft_mask.repeat(view_count, view_count)
        logits_mask = torch.ones_like(soft_mask)
        diagonal = torch.arange(batch_size * view_count, device=features.device)
        logits_mask.scatter_(1, diagonal[:, None], 0)
        soft_mask = soft_mask * logits_mask
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))
        positive_mass = soft_mask.sum(dim=1).clamp_min(1e-12)
        mean_log_prob = (soft_mask * log_prob).sum(dim=1) / positive_mass
        loss = -(self.temperature / self.base_temperature) * mean_log_prob
        return loss.view(view_count, batch_size).mean()


def distribution_logit_adjustment(frequencies: torch.Tensor, strength: float = 0.5) -> torch.Tensor:
    probabilities = frequencies / frequencies.sum().clamp_min(1e-12)
    return torch.log(probabilities.pow(strength) + 1e-12)


def distribution_regularizer(
    logits: torch.Tensor,
    frequencies: torch.Tensor,
    *,
    temperature: float = 0.1,
    power: float = 1.1,
) -> torch.Tensor:
    average = (logits / temperature).softmax(dim=1).mean(dim=0)
    adjusted = average / frequencies.clamp_min(1e-12).pow(power)
    adjusted = adjusted / adjusted.sum().clamp_min(1e-12)
    return -torch.sum(torch.log(adjusted.clamp_min(1e-12).pow(-adjusted))) + float(np.log(float(adjusted.numel())))


def soft_pseudo_label_contrastive_loss(
    *,
    logits: torch.Tensor,
    contrastive_features: torch.Tensor,
    labeled_targets: torch.Tensor,
    labeled_mask: torch.Tensor,
    estimated_frequencies: torch.Tensor,
    logit_adjustment: torch.Tensor,
    num_views: int = 2,
    temperature: float = 0.1,
    known_sampling_power: float = 0.8,
    novel_sampling_power: float = 0.5,
) -> torch.Tensor:
    batch_size = labeled_mask.numel()
    logits_by_view = logits.chunk(num_views)
    probabilities = torch.stack(
        [(view_logits / temperature - logit_adjustment).softmax(dim=1) for view_logits in logits_by_view],
        dim=0,
    ).mean(dim=0)

    labeled_probabilities = probabilities[labeled_mask]
    unlabeled_probabilities = probabilities[~labeled_mask]
    confidence, predicted_classes = unlabeled_probabilities.max(dim=1)
    minimum_frequency = estimated_frequencies.min()
    frequency_ratio = minimum_frequency / estimated_frequencies.clamp_min(1e-12)
    sampling_rates = frequency_ratio.pow(novel_sampling_power)
    known_classes_in_batch = labeled_targets[labeled_mask].unique()
    known_rates = frequency_ratio.pow(known_sampling_power)
    sampling_rates[known_classes_in_batch] = known_rates[known_classes_in_batch]

    selected_global_indices: list[torch.Tensor] = []
    unlabeled_global_indices = torch.arange(batch_size, device=logits.device)[~labeled_mask]
    for class_id in predicted_classes.unique():
        class_positions = torch.nonzero(predicted_classes == class_id, as_tuple=False).flatten()
        draw_count = torch.distributions.Binomial(
            total_count=float(class_positions.numel()),
            probs=sampling_rates[class_id].clamp(0.0, 1.0),
        ).sample().to(torch.long)
        keep_count = min(int(draw_count.item()), class_positions.numel())
        if keep_count:
            class_confidence = confidence[class_positions]
            top_positions = class_positions[torch.topk(class_confidence, k=keep_count).indices]
            selected_global_indices.append(unlabeled_global_indices[top_positions])

    normalized_features = F.normalize(contrastive_features, dim=-1)
    feature_views = normalized_features.chunk(num_views)
    labeled_features = torch.stack([vf[labeled_mask] for vf in feature_views], dim=1)
    pseudo_features = normalized_features.new_empty((0, num_views, normalized_features.shape[-1]))
    selected_probabilities = probabilities.new_empty((0, probabilities.shape[1]))
    if selected_global_indices:
        selected_indices = torch.cat(selected_global_indices)
        pseudo_features = torch.stack([vf[selected_indices] for vf in feature_views], dim=1)
        selected_probabilities = probabilities[selected_indices]

    all_features = torch.cat((labeled_features, pseudo_features), dim=0)
    soft_targets = torch.cat((labeled_probabilities, selected_probabilities), dim=0)
    soft_mask = soft_targets @ soft_targets.T
    soft_mask.fill_diagonal_(1.0)
    return SemiConLoss()(all_features, soft_mask.detach())


def estimate_bacon_freqs_gpu(
    xl: np.ndarray,
    yl: np.ndarray,
    xu: np.ndarray,
    C: int,
    K: int,
    seed: int = 0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """BaCon GPU k-means frequency estimation (zero novel ground truth)."""
    x_all = np.concatenate([xl, xu], axis=0)
    assign = run_greedy_kmeans_gpu(x_all, C, seed=seed)
    n_l = len(xl)
    cluster_counts = np.bincount(assign, minlength=C).astype(np.float64)
    contingency = np.zeros((C, C), dtype=np.int64)
    np.add.at(contingency, (assign[:n_l], yl), 1)
    norm_c = np.divide(contingency, cluster_counts[:, None], out=np.zeros_like(contingency, dtype=np.float64), where=cluster_counts[:, None] > 0)
    rows, cols = linear_sum_assignment(norm_c.max() - norm_c)
    c_for_cls = {int(c): int(r) for r, c in zip(rows, cols)}
    kn_cids = [c_for_cls[k] for k in range(K) if k in c_for_cls]
    est = np.ones(C, dtype=np.float32)
    kn_sup = np.bincount(yl, minlength=K)[:K]
    kn_ord = np.argsort(kn_sup, kind="stable")
    sorted_kn_sz = np.sort(cluster_counts[kn_cids])
    est[kn_ord[: len(sorted_kn_sz)]] = np.maximum(sorted_kn_sz, 1.0)
    nov_cids = sorted(set(range(C)) - set(kn_cids))
    nov_sz = np.sort(cluster_counts[nov_cids])[::-1]
    est[K : K + len(nov_sz)] = np.maximum(nov_sz[: C - K], 1.0)
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.as_tensor(np.maximum(est, 1.0), dtype=torch.float32, device=dev)


def estimate_bacon_freqs_parametric(
    ll: np.ndarray,
    yl: np.ndarray,
    lu: np.ndarray,
    C: int,
    K: int,
    soft_temperature: float = 1.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Parametric-Hungarian soft-count frequency estimation (exact prototail-kit BaCon parity, zero novel GT)."""
    logits = np.concatenate([ll, lu], axis=0).astype(np.float64)
    n_l = len(ll)
    scaled = logits / float(soft_temperature)
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exp_logits = np.exp(scaled)
    probs = exp_logits / np.maximum(exp_logits.sum(axis=1, keepdims=True), 1e-12)

    known_probs = probs[:n_l, :K]
    onehot = (yl[:, None] == np.arange(K)[None, :]).astype(np.float64)
    contingency = known_probs.T @ onehot
    pred_rows, _ = linear_sum_assignment(-contingency)
    matched_preds = set(int(p) for p in pred_rows)

    soft_counts = probs.sum(axis=0)
    est = np.ones(C, dtype=np.float64)
    known_bincount = np.bincount(yl.astype(np.int64), minlength=K)[:K].astype(np.float64)
    est[:K] = np.maximum(known_bincount, 1.0)
    unmatched_mass = sorted((float(soft_counts[p]) for p in range(C) if p not in matched_preds), reverse=True)
    for i, mass in enumerate(unmatched_mass[: max(0, C - K)]):
        est[K + i] = max(float(mass), 1.0)
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.as_tensor(np.maximum(est, 1.0), dtype=torch.float32, device=dev)
