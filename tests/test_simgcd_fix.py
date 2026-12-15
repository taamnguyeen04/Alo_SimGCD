"""Unit tests for simgcd-fix-v1. CPU only, no data, no DINOv2 (~20 s).

    python -m pytest -q tests/test_simgcd_fix.py      (or)   python tests/test_simgcd_fix.py
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'tests'))
os.chdir(REPO)

from _tiny import TinyViT, FakeGCD, make_fake_splits, train_tf, DIM  # noqa: E402


class _Log:
    def info(self, *a, **k):
        pass

    warning = info


def _args(**kw):
    base = dict(lr=0.1, momentum=0.9, weight_decay=5e-5, part_late_lr=0.0, use_parts=True, num_slots=3,
                part_lambda=0.5, gate_init=-1.0, aux_detach_global=False, aux_detach_patches=False,
                feat_dim=DIM, num_classes=10, num_labeled_classes=6, aux_weight=0.5,
                ablate_adaptive_capacity=False, logger=_Log())
    base.update(kw)
    return SimpleNamespace(**base)


def _model(args):
    import train as T
    from model import DINOHead
    from backbone_adapter import set_finetune_blocks
    bb = TinyViT()
    set_finetune_blocks(bb, 11)
    return T.wrap_model(bb, DINOHead(DIM, args.num_classes, nlayers=3), args)


# ---------------- F8 audit map (CUB raw ids vs training ids) ----------------
class _FakeCub(torch.utils.data.Dataset):
    def __init__(self):
        self.data = pd.DataFrame({'img_id': [1, 2, 3], 'target': [6, 51, 120]})  # 1-based raw
        self.uq_idxs = np.array([10, 11, 12])
        remap = {5: 0, 50: 1, 119: 150}
        self.target_transform = lambda x: remap[x]

    def __len__(self):
        return 3

    def __getitem__(self, i):
        return None, self.target_transform(int(self.data.iloc[i].target) - 1), self.uq_idxs[i]


def test_audit_map_matches_getitem_labels_cub():
    from pseudo import build_uq_to_true_label, count_labeled_per_class
    ds = _FakeCub()
    m = build_uq_to_true_label(ds)
    assert [m[int(u)] for u in ds.uq_idxs] == [ds[i][1] for i in range(3)] == [0, 1, 150]
    counts = {}
    count_labeled_per_class(ds, counts)
    assert counts == {0: 1, 1: 1, 150: 1}


def test_audit_map_matches_getitem_labels_targets_style():
    from pseudo import build_uq_to_true_label
    known, novel, lab, unl, test = make_fake_splits()
    mapping = {c: i for i, c in enumerate(known + novel)}
    unl.target_transform = lambda x: mapping[x]
    m = build_uq_to_true_label(unl)
    assert all(m[int(unl[i][2])] == unl[i][1] for i in range(len(unl)))


# ---------------- F7 pseudo samples re-read with fresh augmentation ----------------
def test_reload_pseudo_dataset_gives_fresh_distinct_views():
    from pseudo import ReloadPseudoDataset
    from model import ContrastiveLearningViewGenerator
    _, _, _, unl, _ = make_fake_splits()
    unl.transform = ContrastiveLearningViewGenerator(train_tf, n_views=2)
    uq = int(unl.uq_idxs[5])
    ds = ReloadPseudoDataset([{'uq_idx': uq, 'label': 7, 'confidence': 0.9}], unl)
    views, label, uq_out = ds[0]
    assert label == 7 and int(uq_out) == uq and len(views) == 2
    assert not torch.equal(views[0], views[1]), 'two views must be different augmentations'
    views2, _, _ = ds[0]
    assert not torch.equal(views[0], views2[0]), 're-reading must re-augment'


def test_reload_pseudo_rejects_unknown_uq():
    from pseudo import ReloadPseudoDataset
    _, _, _, unl, _ = make_fake_splits()
    with pytest.raises(KeyError):
        ReloadPseudoDataset([{'uq_idx': 10 ** 9, 'label': 0}], unl)


# ---------------- F6 block 11 in exactly one optimizer ----------------
def test_block11_only_in_main_optimizer():
    import train as T
    args = _args()
    model = _model(args)
    opt, opt_part, opt_gate = T.build_optimizers(model, args)
    ids = lambda o: {id(p) for g in o.param_groups for p in g['params']}  # noqa: E731
    blk11 = {id(p) for n, p in model.backbone.named_parameters() if n.startswith('blocks.11.')}
    assert blk11 and blk11 <= ids(opt)
    assert not (blk11 & ids(opt_part)) and not (blk11 & ids(opt_gate))
    part = {id(p) for p in model.part_module.parameters()} | {id(model.part_bank.gate_logits)}
    assert not (part & ids(opt)), 'part params must not be in the main optimizer'
    # legacy behaviour still reachable for ablation
    opt, opt_part, _ = T.build_optimizers(model, _args(part_late_lr=0.01))
    assert blk11 <= ids(opt_part)


# ---------------- F4 gradient channels of the auxiliary fused CE ----------------
def _aux_grads(**flags):
    torch.manual_seed(0)
    args = _args(**flags)
    model = _model(args)
    model.train()
    x = torch.randn(4, 3, 32, 32)
    y = torch.tensor([0, 1, 2, 3])
    _, fused = model(x)
    torch.nn.functional.cross_entropy(fused / 0.1, y).backward()
    g_head = model.projector.last_layer.weight_v.grad
    g_b11 = sum(p.grad.abs().sum() for n, p in model.backbone.named_parameters()
                if n.startswith('blocks.11.') and p.grad is not None)
    g_q = model.part_module.queries.grad
    return (0.0 if g_head is None else g_head.abs().sum().item()), float(g_b11), g_q.abs().sum().item()


def test_aux_ce_channels():
    h, b, q = _aux_grads()
    assert h > 0 and b > 0 and q > 0
    h, b, q = _aux_grads(aux_detach_global=True)
    assert h == 0 and b > 0 and q > 0          # only patches -> block 11 remains
    h, b, q = _aux_grads(aux_detach_global=True, aux_detach_patches=True)
    assert h == 0 and b == 0 and q > 0         # part branch learns alone


# ---------------- F3 tail-aware capacity ----------------
def test_target_capacity_monotone_and_bounded():
    from part_modules import compute_target_capacity
    pi = torch.tensor([400., 100., 20., 5.])
    t = compute_target_capacity(pi, 3)
    assert torch.all(t[:-1] >= t[1:]) and float(t.max()) == 3.0 and float(t.min()) == 1.0
    assert torch.allclose(compute_target_capacity(torch.ones(5), 3), torch.full((5,), 3.0))


def test_dist_est_ranks_known_counts():
    from dist_est import estimate_counts_from_features
    rng = np.random.RandomState(0)
    sizes = [80, 40, 20, 60, 10, 30]          # 4 known (0..3) + 2 novel (4,5)
    centers = rng.randn(6, 16) * 6
    feats, targets, mask = [], [], []
    for c, n in enumerate(sizes):
        feats.append(centers[c] + rng.randn(n, 16))
        targets += [c] * n
        mask += [c < 4 and i < n // 2 for i in range(n)]
    est = estimate_counts_from_features(np.concatenate(feats).astype(np.float32), np.array(targets),
                                        np.array(mask), num_labeled=4, num_classes=6, n_init=5)
    assert list(np.argsort(-est[:4])) == list(np.argsort(-np.array(sizes[:4])))
    assert sorted(est[4:].tolist(), reverse=True) == sorted([10.0, 30.0], reverse=True)


# ---------------- F2 / guards ----------------
def test_validate_args_rejects_test_selection_and_bad_combos():
    import train as T
    p = T.build_parser()
    for bad in (['--early_stop_patience', '5'], ['--use_parts', '--xce_weight', '0.5'],
                ['--eval_primary', 'km_concat'], ['--aux_detach_global'], ['--eval_funcs', 'v2p'],
                ['--teacher_fused']):
        with pytest.raises(SystemExit):
            T.validate_args(p.parse_args(bad), p)
    T.validate_args(p.parse_args(['--use_parts', '--aux_detach_global']), p)


def test_imb_ratio_guard_for_unsupported_dataset():
    from data.get_datasets import get_datasets
    args = SimpleNamespace(imb_ratio=20, train_classes=range(80), prop_train_labels=0.5)
    with pytest.raises(ValueError, match='not supported'):
        get_datasets('cifar100', None, None, args)


def test_prototype_ema_math_unchanged():
    from part_modules import PartPrototypeBank
    torch.manual_seed(0)
    bank = PartPrototypeBank(4, 3, 8)
    P0 = bank.prototypes.clone()
    r = torch.nn.functional.normalize(torch.randn(5, 3, 8), dim=-1)
    lab = torch.tensor([1, 1, 2, 2, 2])
    bank.update_ema(r, lab)
    exp1 = torch.nn.functional.normalize(0.99 * P0[1] + 0.01 * r[:2].mean(0), dim=-1)
    assert torch.allclose(bank.prototypes[1], exp1, atol=1e-6)
    assert torch.equal(bank.prototypes[0], P0[0]) and torch.equal(bank.prototypes[3], P0[3])


if __name__ == '__main__':
    sys.exit(pytest.main(['-q', __file__]))
