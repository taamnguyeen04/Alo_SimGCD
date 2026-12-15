"""Unit tests for M1 / LP-FT on SimGCD (simgcd-m1-v1). CPU only, no data, no DINOv2.

    python -m pytest -q tests/test_lpft.py
"""
import json
import math
import os
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
from loguru import logger as _loguru_logger
from torch.optim import SGD, lr_scheduler

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'tests'))
os.chdir(REPO)

import lpft  # noqa: E402
from _tiny import DIM, TinyViT, install_fakes  # noqa: E402


class _SilentLog:
    def info(self, *a, **k):
        pass

    warning = info


def _reset_loguru():
    _loguru_logger.remove()
    _loguru_logger.add(sys.stderr, level='WARNING')


def _make_args(**kw):
    base = dict(
        lr=0.1, momentum=0.9, weight_decay=5e-5, epochs=200, grad_from_block=11,
        part_late_lr=0.0, use_parts=False, num_slots=3, part_lambda=0.5, gate_init=-1.0,
        aux_detach_global=False, aux_detach_patches=False, feat_dim=DIM,
        num_classes=10, num_labeled_classes=6, aux_weight=0.5,
        ablate_adaptive_capacity=False, head_warmup_epochs=0, bb_ramp_epochs=0,
        bb_lr_scale=1.0, logger=_SilentLog(),
    )
    base.update(kw)
    return SimpleNamespace(**base)


def _build_tiny_model(args, grad_from_block=None):
    import train as T
    from backbone_adapter import set_finetune_blocks
    from model import DINOHead
    g = args.grad_from_block if grad_from_block is None else grad_from_block
    bb = TinyViT()
    set_finetune_blocks(bb, g)
    return T.wrap_model(bb, DINOHead(DIM, args.num_classes, nlayers=3), args)


def _run_main(argv, log_dir):
    import train as T
    install_fakes(T)
    _reset_loguru()
    try:
        T.main(argv)
    finally:
        _reset_loguru()
    with open(os.path.join(log_dir, 'log.txt'), encoding='utf-8') as f:
        return f.read()


def _extract_lpft_lines(log_text):
    out = []
    for line in log_text.splitlines():
        idx = line.find('[LPFT] ep')
        if idx != -1:
            out.append(line[idx:])
    return out


def _extract_drift_map(log_text):
    res = {}
    for m in re.finditer(r'\[DRIFT\] ep(\d+) bb_rel_drift=([^\s]+)', log_text):
        res[int(m.group(1))] = m.group(2)
    return res


# ---------------------------------------------------------------------------
# T1: bb_lr_multiplier, cosine_factor, recipe_name, phase, lpft_active
# ---------------------------------------------------------------------------
def test_t1_bb_lr_multiplier_and_helpers():
    # (5, 3, 0.2) -> M1
    m1 = [lpft.bb_lr_multiplier(e, 5, 3, 0.2) for e in range(10)]
    assert m1[:5] == [0.0] * 5
    assert math.isclose(m1[5], 0.2 / 3.0, rel_tol=1e-12)
    assert math.isclose(m1[6], 0.4 / 3.0, rel_tol=1e-12)
    assert all(math.isclose(x, 0.2, rel_tol=1e-12) for x in m1[7:])

    # (5, 3, 1.0) -> HW
    hw = [lpft.bb_lr_multiplier(e, 5, 3, 1.0) for e in range(10)]
    assert hw[:5] == [0.0] * 5
    assert math.isclose(hw[5], 1.0 / 3.0, rel_tol=1e-12)
    assert math.isclose(hw[6], 2.0 / 3.0, rel_tol=1e-12)
    assert all(math.isclose(x, 1.0, rel_tol=1e-12) for x in hw[7:])

    # (0, 0, 0.2) -> LR02
    lr02 = [lpft.bb_lr_multiplier(e, 0, 0, 0.2) for e in range(5)]
    assert all(math.isclose(x, 0.2, rel_tol=1e-12) for x in lr02)

    # (5, 0, 0.2) -> warmup without ramp
    nr = [lpft.bb_lr_multiplier(e, 5, 0, 0.2) for e in range(8)]
    assert nr[:5] == [0.0] * 5
    assert all(math.isclose(x, 0.2, rel_tol=1e-12) for x in nr[5:])

    # (0, 2, 0.2) -> ramp without warmup
    nw = [lpft.bb_lr_multiplier(e, 0, 2, 0.2) for e in range(5)]
    assert math.isclose(nw[0], 0.1, rel_tol=1e-12)
    assert all(math.isclose(x, 0.2, rel_tol=1e-12) for x in nw[1:])

    # recipe_name and phase
    assert lpft.recipe_name(0, 0, 1.0) == 'off'
    assert lpft.recipe_name(5, 3, 0.2) == 'M1'
    assert lpft.recipe_name(5, 3, 1.0) == 'HW'
    assert lpft.recipe_name(0, 0, 0.2) == 'LR02'
    assert lpft.recipe_name(2, 1, 0.2) == 'custom'
    assert lpft.phase(0.0, 0.2) == 'frozen'
    assert lpft.phase(0.1, 0.2) == 'ramp'
    assert lpft.phase(0.2, 0.2) == 'full'

    # cosine_factor matches PyTorch CosineAnnealingLR
    p = nn.Parameter(torch.zeros(1))
    opt = SGD([p], lr=0.1)
    sched = lr_scheduler.CosineAnnealingLR(opt, T_max=200, eta_min=0.1 * 1e-3)
    for ep in range(200):
        expected = 0.1 * lpft.cosine_factor(ep, 200)
        assert math.isclose(opt.param_groups[0]['lr'], expected, rel_tol=1e-12)
        sched.step()


# ---------------------------------------------------------------------------
# T2: LP-FT off keeps exact 2 groups & CosineAnnealingLR; on uses 4 groups + LambdaLR
# ---------------------------------------------------------------------------
def test_t2_lpft_off_preserves_optimizer_and_scheduler():
    import train as T
    from model import get_params_groups

    args_off = _make_args(use_parts=False)
    model = _build_tiny_model(args_off)
    ref = get_params_groups(model)
    opt, opt_part, opt_gate = T.build_optimizers(model, args_off)
    assert opt_part is None and opt_gate is None
    assert len(opt.param_groups) == 2
    for g_got, g_ref in zip(opt.param_groups, ref):
        assert [id(p) for p in g_got['params']] == [id(p) for p in g_ref['params']]
    assert opt.param_groups[1]['weight_decay'] == 0.0
    sched = T.build_scheduler(opt, args_off)
    assert isinstance(sched, lr_scheduler.CosineAnnealingLR)

    # LP-FT on -> 4 groups [head_reg, head_noreg, bb_reg, bb_noreg] + LambdaLR
    args_on = _make_args(use_parts=False, head_warmup_epochs=5, bb_ramp_epochs=3, bb_lr_scale=0.2)
    opt_on, _, _ = T.build_optimizers(model, args_on)
    assert len(opt_on.param_groups) == 4
    assert [g['role'] for g in opt_on.param_groups] == ['head', 'head', 'bb', 'bb']
    assert opt_on.param_groups[1]['weight_decay'] == 0.0
    assert opt_on.param_groups[3]['weight_decay'] == 0.0
    assert all(g['lr'] == args_on.lr for g in opt_on.param_groups)
    sched_on = T.build_scheduler(opt_on, args_on)
    assert isinstance(sched_on, lr_scheduler.LambdaLR)


# ---------------------------------------------------------------------------
# T3: Bit-exact freeze through ep1, unfreeze at ep2, exact lr_bb at ep2
# ---------------------------------------------------------------------------
def test_t3_end_to_end_freeze_unfreeze_and_lr(tmp_path):
    import train as T
    install_fakes(T)

    # Capture initial seed-0 head weights to verify head moved during frozen warmup
    torch.manual_seed(0)
    init_args = _make_args(backbone='dinov2_vitb14', use_parts=False, num_classes=10,
                           num_labeled_classes=6, num_unlabeled_classes=4, warmup_model_dir=None)
    init_model = T.build_model(init_args)
    head_init = {k: v.detach().float().cpu().clone()
                 for k, v in init_model.state_dict().items() if k.startswith('1.')}

    lr = 0.05
    log_dir = os.path.join(str(tmp_path), 'simgcd', 'log', 't3_run')
    argv = [
        '--dataset_name', 'fake', '--batch_size', '16', '--num_workers', '0',
        '--epochs', '4', '--lr', str(lr), '--print_freq', '1000', '--no_tqdm',
        '--seed', '0', '--exact_log_dir', '--exp_root', str(tmp_path), '--exp_name', 't3_run',
        '--kmeans_eval_freq', '0', '--final_kmeans_seeds', '0',
        '--warmup_teacher_temp_epochs', '2', '--memax_weight', '2',
        '--head_warmup_epochs', '2', '--bb_ramp_epochs', '1', '--bb_lr_scale', '0.2',
        '--snapshot_epochs', '2,3',
    ]
    log = _run_main(argv, log_dir)

    ckpt_dir = os.path.join(log_dir, 'checkpoints')
    ck_final = torch.load(os.path.join(ckpt_dir, 'model.pt'), map_location='cpu', weights_only=False)
    bb_init = ck_final['bb_init']
    snap_ep1 = torch.load(os.path.join(ckpt_dir, 'model.snap_ep002.pt'), map_location='cpu', weights_only=False)['model']
    snap_ep2 = torch.load(os.path.join(ckpt_dir, 'model.snap_ep003.pt'), map_location='cpu', weights_only=False)['model']

    bb_keys = [k for k in snap_ep1 if k.startswith('0.blocks.11.')]
    assert len(bb_keys) == len(bb_init) and len(bb_keys) > 0

    # End of ep1: backbone bit-equal to theta0, head changed
    for k, p0 in zip(bb_keys, bb_init):
        assert torch.equal(snap_ep1[k].float().cpu(), p0), f'{k} moved during warmup'
    assert any(not torch.equal(snap_ep1[k].float().cpu(), head_init[k]) for k in head_init), \
        'head must move during warmup'

    # End of ep2: backbone moved
    assert any(not torch.equal(snap_ep2[k].float().cpu(), p0) for k, p0 in zip(bb_keys, bb_init)), \
        'backbone must move after unfreeze'

    # Logged lr_bb at ep2 == lr * cosine_factor(2, 4) * 0.2
    m = re.search(r'\[LPFT\] ep2 phase=full mult=0\.2000 lr_head=([0-9.]+) lr_bb=([0-9.]+)', log)
    assert m is not None, log
    expected_lr_bb = lr * lpft.cosine_factor(2, 4) * 0.2
    assert math.isclose(float(m.group(2)), expected_lr_bb, abs_tol=1e-6)
    drifts = _extract_drift_map(log)
    assert drifts[0] == '0.000000' and drifts[1] == '0.000000'
    assert float(drifts[2]) > 0.0


# ---------------------------------------------------------------------------
# T4: No momentum buffer created for backbone params during frozen warmup
# ---------------------------------------------------------------------------
def test_t4_no_momentum_buffer_during_freeze():
    import train as T
    torch.manual_seed(0)
    args = _make_args(use_parts=False, head_warmup_epochs=5, bb_ramp_epochs=3, bb_lr_scale=0.2)
    model = _build_tiny_model(args)
    opt, _, _ = T.build_optimizers(model, args)
    bb_params = args._bb_params
    lpft.set_backbone_trainable(bb_params, False)

    x = torch.randn(4, 3, 32, 32)
    y = torch.tensor([0, 1, 2, 3])
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        _, logits = model(x)
        nn.functional.cross_entropy(logits / 0.1, y).backward()
        opt.step()

    for p in bb_params:
        assert p.grad is None
        assert 'momentum_buffer' not in opt.state.get(p, {})
    head_params = opt.param_groups[0]['params']
    assert any('momentum_buffer' in opt.state.get(p, {}) for p in head_params)


# ---------------------------------------------------------------------------
# T5: --use_parts during freeze: backbone grads None, part_module grads non-zero
# ---------------------------------------------------------------------------
def test_t5_use_parts_frozen_backbone_grads_none_part_grads_nonzero():
    import train as T
    torch.manual_seed(0)
    args = _make_args(use_parts=True, head_warmup_epochs=5, bb_ramp_epochs=3, bb_lr_scale=0.2)
    model = _build_tiny_model(args)
    opt, opt_part, opt_gate = T.build_optimizers(model, args)
    lpft.set_backbone_trainable(args._bb_params, False)

    opt.zero_grad(set_to_none=True)
    opt_part.zero_grad(set_to_none=True)
    opt_gate.zero_grad(set_to_none=True)
    x = torch.randn(4, 3, 32, 32)
    y = torch.tensor([0, 1, 2, 3])
    _, fused = model(x)
    loss = nn.functional.cross_entropy(fused / 0.1, y) + nn.functional.cross_entropy(model.last_global_logits / 0.1, y)
    loss.backward()

    for name, p in model.backbone.named_parameters():
        assert p.grad is None, f'backbone param {name} received grad while frozen'
    part_grad_norm = sum(p.grad.abs().sum().item() for p in model.part_module.parameters() if p.grad is not None)
    assert part_grad_norm > 0.0


# ---------------------------------------------------------------------------
# T6: --grad_from_block 10 captures blocks 10-11; blocks < 10 never trainable
# ---------------------------------------------------------------------------
def test_t6_grad_from_block_10_never_unfreezes_earlier_blocks():
    import train as T
    from backbone_adapter import parse_block_index

    args = _make_args(use_parts=False, grad_from_block=10,
                      head_warmup_epochs=2, bb_ramp_epochs=2, bb_lr_scale=0.2)
    model = _build_tiny_model(args, grad_from_block=10)
    opt, _, _ = T.build_optimizers(model, args)

    bb_ids = {id(p) for p in args._bb_params}
    expected_ids = {id(p) for n, p in model[0].named_parameters()
                    if (parse_block_index(n) is not None and parse_block_index(n) >= 10)}
    assert bb_ids == expected_ids and len(bb_ids) > 0

    for ep in range(6):
        mult = lpft.bb_lr_multiplier(ep, 2, 2, 0.2)
        lpft.set_backbone_trainable(args._bb_params, mult > 0.0)
        for name, p in model[0].named_parameters():
            idx = parse_block_index(name)
            if idx is None or idx < 10:
                assert not p.requires_grad, f'{name} became trainable at ep{ep}'
            else:
                assert p.requires_grad == (mult > 0.0)


# ---------------------------------------------------------------------------
# T7: Resume parity (inside frozen phase AND into ramp phase)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('w,r', [(2, 1), (1, 2)])
def test_t7_resume_in_frozen_and_ramp(tmp_path, w, r):
    base = [
        '--dataset_name', 'fake', '--batch_size', '16', '--num_workers', '0',
        '--epochs', '6', '--lr', '0.05', '--print_freq', '1000', '--no_tqdm',
        '--seed', '0', '--exact_log_dir', '--exp_root', str(tmp_path),
        '--kmeans_eval_freq', '0', '--final_kmeans_seeds', '0',
        '--warmup_teacher_temp_epochs', '2', '--memax_weight', '2',
        '--head_warmup_epochs', str(w), '--bb_ramp_epochs', str(r), '--bb_lr_scale', '0.2',
    ]
    cont_dir = os.path.join(str(tmp_path), 'simgcd', 'log', f'cont_{w}_{r}')
    log_cont = _run_main(base + ['--exp_name', f'cont_{w}_{r}'], cont_dir)

    part1_dir = os.path.join(str(tmp_path), 'simgcd', 'log', f'part1_{w}_{r}')
    _run_main(base + ['--exp_name', f'part1_{w}_{r}', '--max_hours', '1e-9'], part1_dir)
    ckpt = os.path.join(part1_dir, 'checkpoints', 'model.pt')
    assert os.path.isfile(ckpt)

    part2_dir = os.path.join(str(tmp_path), 'simgcd', 'log', f'part2_{w}_{r}')
    log_part2 = _run_main(base + ['--exp_name', f'part2_{w}_{r}', '--resume', ckpt], part2_dir)

    cont_lpft = [ln for ln in _extract_lpft_lines(log_cont) if not ln.startswith('[LPFT] ep0 ')]
    part2_lpft = _extract_lpft_lines(log_part2)
    assert len(cont_lpft) == 5 and part2_lpft == cont_lpft

    drifts = _extract_drift_map(log_part2)
    assert len(drifts) == 5
    assert all(v != 'n/a' for v in drifts.values())
    for ep in range(1, w):
        assert drifts[ep] == '0.000000'


# ---------------------------------------------------------------------------
# T9: validate_args & A9 hard guards
# ---------------------------------------------------------------------------
def test_t9_validate_args_and_empty_backbone_guard():
    import train as T
    p = T.build_parser()
    bad_cases = [
        ['--head_warmup_epochs', '5', '--part_late_lr', '0.01'],
        ['--head_warmup_epochs', '5', '--bb_ramp_epochs', '3', '--epochs', '8'],
        ['--head_warmup_epochs', '5', '--bb_ramp_epochs', '3', '--epochs', '6'],
        ['--bb_lr_scale', '0.0'],
        ['--bb_lr_scale', '-0.2'],
        ['--bb_lr_scale', '1.5'],
        ['--head_warmup_epochs', '-1'],
        ['--bb_ramp_epochs', '-1'],
        ['--head_warmup_epochs', '5', '--grad_from_block', '12'],
    ]
    for bad in bad_cases:
        with pytest.raises(SystemExit):
            T.validate_args(p.parse_args(bad), p)

    # Also verify build_optimizers rejects an actually empty backbone param list
    args = _make_args(head_warmup_epochs=2, bb_ramp_epochs=1, bb_lr_scale=0.2, grad_from_block=12)
    model = _build_tiny_model(args, grad_from_block=12)
    with pytest.raises(ValueError, match='empty'):
        T.build_optimizers(model, args)

    # Valid M1 / HW / LR02 pass
    for good in (
        ['--head_warmup_epochs', '5', '--bb_ramp_epochs', '3', '--bb_lr_scale', '0.2'],
        ['--head_warmup_epochs', '5', '--bb_ramp_epochs', '3', '--bb_lr_scale', '1.0'],
        ['--bb_lr_scale', '0.2'],
    ):
        T.validate_args(p.parse_args(good), p)


def test_a9_hard_guards_and_missing_bb_init_resume(tmp_path):
    """Verify A9 RuntimeErrors fire on invariant violations and legacy resume logs n/a."""
    import train as T

    # 1. Missing bb_init in resumed checkpoint -> [DRIFT] logs n/a, no crash
    base = [
        '--dataset_name', 'fake', '--batch_size', '16', '--num_workers', '0',
        '--epochs', '3', '--lr', '0.05', '--print_freq', '1000', '--no_tqdm',
        '--seed', '0', '--exact_log_dir', '--exp_root', str(tmp_path),
        '--kmeans_eval_freq', '0', '--final_kmeans_seeds', '0',
        '--warmup_teacher_temp_epochs', '1', '--memax_weight', '2',
    ]
    p1_dir = os.path.join(str(tmp_path), 'simgcd', 'log', 'legacy_p1')
    _run_main(base + ['--exp_name', 'legacy_p1', '--max_hours', '1e-9'], p1_dir)
    ckpt = os.path.join(p1_dir, 'checkpoints', 'model.pt')
    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    ck.pop('bb_init', None)
    torch.save(ck, ckpt)

    p2_dir = os.path.join(str(tmp_path), 'simgcd', 'log', 'legacy_p2')
    log_p2 = _run_main(base + ['--exp_name', 'legacy_p2', '--resume', ckpt], p2_dir)
    drifts = _extract_drift_map(log_p2)
    assert drifts[1] == 'n/a' and drifts[2] == 'n/a'

    # 2. A9 helper check: _backbone_bit_equal detects 1-ULP perturbation
    t0 = [torch.ones(4, dtype=torch.float32)]
    p = [nn.Parameter(torch.ones(4, dtype=torch.float32))]
    assert T._backbone_bit_equal(p, t0)
    with torch.no_grad():
        p[0][0] = torch.nextafter(p[0][0], torch.tensor(2.0))
    assert not T._backbone_bit_equal(p, t0)


# ---------------------------------------------------------------------------
# T8: BaCon verbatim MMF split & calculate_acc + B2-B5 outputs
# ---------------------------------------------------------------------------
def _bacon_ref_set_args_mmf(targets_list, num_labeled_classes):
    """Verbatim reference of BaCon alogcd_fglt/util/cluster_and_log_utils.py::set_args_mmf."""
    t = torch.tensor(targets_list)
    known = t[t < num_labeled_classes]
    unknown = t[t >= num_labeled_classes]

    k_cls_idx, ins_num = torch.unique(known, return_counts=True)
    val, _ = torch.sort(ins_num, descending=True)
    if len(k_cls_idx) == 5:
        many_thre, few_thre = val[1], val[2]
    else:
        many_thre = val[int(1 / 3 * len(k_cls_idx))]
        few_thre = val[int(2 / 3 * len(k_cls_idx))]
    km = k_cls_idx[ins_num > many_thre]
    kf = k_cls_idx[ins_num < few_thre]
    kmed = k_cls_idx[(ins_num <= many_thre) & (ins_num >= few_thre)]

    uk_cls_idx, ins_num = torch.unique(unknown, return_counts=True)
    val, _ = torch.sort(ins_num, descending=True)
    if len(k_cls_idx) == 5:
        many_thre, few_thre = val[1], val[2]
    else:
        many_thre = val[int(1 / 3 * len(uk_cls_idx))]
        few_thre = val[int(2 / 3 * len(uk_cls_idx))]
    um = uk_cls_idx[ins_num > many_thre]
    uf = uk_cls_idx[ins_num < few_thre]
    umed = uk_cls_idx[(ins_num <= many_thre) & (ins_num >= few_thre)]
    return km, kmed, kf, um, umed, uf


def _bacon_ref_calculate_acc(ind_map, w, list_targets):
    """Verbatim reference of BaCon alogcd_fglt/util/cluster_and_log_utils.py::calculate_acc."""
    acc_list = []
    for targets in list_targets:
        if targets is None:
            acc_list.append(-1.)
            continue
        targets = targets.numpy().tolist()
        acc = 0
        total_instances = 0
        for i in targets:
            acc += w[ind_map[i], i]
            total_instances += sum(w[:, i])
        if total_instances != 0:
            acc /= total_instances
            acc_list.append(acc * 100)
        else:
            acc_list.append(-1.)
    return acc_list


def test_t8_mmf_and_calculate_acc_match_bacon():
    from util.cluster_and_log_utils import (
        MMF_KEYS, calculate_acc, compute_mmf_from_assignment,
        set_args_mmf, split_cluster_acc_v2,
    )

    # 1. Hand-computed 6 known + 6 novel example with non-identity target_transform
    # Known counts: c0=60, c1=50, c2=40, c3=30, c4=20, c5=10
    # Sorted desc: [60, 50, 40, 30, 20, 10] -> idx 2=40 (many_thre), idx 4=20 (few_thre)
    # >40: {0, 1}; [20..40]: {2, 3, 4}; <20: {5}
    # Novel counts: c6=55, c7=45, c8=35, c9=25, c10=15, c11=5
    # >35: {6, 7}; [15..35]: {8, 9, 10}; <15: {11}
    counts = [60, 50, 40, 30, 20, 10, 55, 45, 35, 25, 15, 5]
    raw_offset = 100
    lab_raw, unl_raw = [], []
    for c, n in enumerate(counts):
        if c < 6:
            lab_raw += [raw_offset + c] * (n // 2)
            unl_raw += [raw_offset + c] * (n - n // 2)
        else:
            unl_raw += [raw_offset + c] * n

    lab_ds = SimpleNamespace(
        targets=lab_raw, uq_idxs=np.arange(len(lab_raw)),
        target_transform=lambda x: x - raw_offset,
    )
    unl_ds = SimpleNamespace(
        targets=unl_raw, uq_idxs=np.arange(len(lab_raw), len(lab_raw) + len(unl_raw)),
        target_transform=lambda x: x - raw_offset,
    )
    loader = SimpleNamespace(dataset=SimpleNamespace(labelled_dataset=lab_ds, unlabelled_dataset=unl_ds))
    args = SimpleNamespace(num_labeled_classes=6, logger=_SilentLog())
    set_args_mmf(args, loader)

    assert args.known_many_cls.tolist() == [0, 1]
    assert args.known_median_cls.tolist() == [2, 3, 4]
    assert args.known_few_cls.tolist() == [5]
    assert args.unknown_many_cls.tolist() == [6, 7]
    assert args.unknown_median_cls.tolist() == [8, 9, 10]
    assert args.unknown_few_cls.tolist() == [11]

    # Exact match with verbatim BaCon set_args_mmf
    flat_true = [c for c, n in enumerate(counts) for _ in range(n)]
    ref_groups = _bacon_ref_set_args_mmf(flat_true, 6)
    got_groups = (args.known_many_cls, args.known_median_cls, args.known_few_cls,
                  args.unknown_many_cls, args.unknown_median_cls, args.unknown_few_cls)
    for g, r in zip(got_groups, ref_groups):
        assert torch.equal(g, r)

    # Every class in exactly one group
    all_seen = [int(c) for g in got_groups for c in g.tolist()]
    assert sorted(all_seen) == list(range(12))

    # Hand-computed Hungarian + calculate_acc (perm shifts class c -> (c + 3) % 12)
    # 4 samples per class:
    #   c0,c1 (KMany): 4/4 and 3/4 correct -> 7/8 = 87.5%
    #   c2,c3,c4 (KMed): 4/4, 2/4, 2/4 -> 8/12 = 66.6667%
    #   c5 (KFew): 1/4 = 25.0%  (wait: keep >=2/4 or distinct so Hungarian maps cleanly!)
    # Use 10 samples per class with >=6 correct so Hungarian uniquely maps (c+3)%12 -> c
    y_true, y_pred = [], []
    correct_per_c = [10, 8, 9, 7, 8, 6, 10, 9, 8, 7, 6, 7]
    for c, k_ok in enumerate(correct_per_c):
        mapped = (c + 3) % 12
        wrong = (c + 4) % 12
        y_true += [c] * 10
        y_pred += [mapped] * k_ok + [wrong] * (10 - k_ok)
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    mask = y_true < 6

    _, _, _, ind_map, w = split_cluster_acc_v2(y_true, y_pred, mask, return_assignment=True)
    got_pct = calculate_acc(ind_map, w, list(got_groups))
    ref_pct = _bacon_ref_calculate_acc(ind_map, w, list(ref_groups))
    assert got_pct == ref_pct
    expected_pct = [
        (10 + 8) / 20 * 100,
        (9 + 7 + 8) / 30 * 100,
        6 / 10 * 100,
        (10 + 9) / 20 * 100,
        (8 + 7 + 6) / 30 * 100,
        7 / 10 * 100,
    ]
    for a, b in zip(got_pct, expected_pct):
        assert math.isclose(a, b, rel_tol=1e-12)

    mmf_frac = compute_mmf_from_assignment(ind_map, w, args)
    assert list(mmf_frac.keys()) == list(MMF_KEYS)
    for k, exp in zip(MMF_KEYS, expected_pct):
        assert math.isclose(mmf_frac[k], exp / 100.0, rel_tol=1e-12)

    # 2. CIFAR-10 special case (5 known + 5 novel) matches BaCon verbatim
    c10_counts = [100, 80, 60, 40, 20, 90, 70, 50, 30, 10]
    c10_targets = [c for c, n in enumerate(c10_counts) for _ in range(n)]
    c10_ds = SimpleNamespace(targets=c10_targets, uq_idxs=np.arange(len(c10_targets)), target_transform=None)
    c10_args = SimpleNamespace(num_labeled_classes=5, logger=_SilentLog())
    set_args_mmf(c10_args, SimpleNamespace(dataset=c10_ds))
    c10_ref = _bacon_ref_set_args_mmf(c10_targets, 5)
    c10_got = (c10_args.known_many_cls, c10_args.known_median_cls, c10_args.known_few_cls,
               c10_args.unknown_many_cls, c10_args.unknown_median_cls, c10_args.unknown_few_cls)
    for g, r in zip(c10_got, c10_ref):
        assert torch.equal(g, r)


def test_b2_to_b5_outputs_and_effrank(tmp_path):
    """Verify eval_history.jsonl, final_metrics.json (MMF + EffRank), and final_preds_*.npz (cls fp16 + uq)."""
    import train as T
    from util.cluster_and_log_utils import MMF_KEYS

    # Hand-checked EffRank: 4 orthogonal unit vectors in R^8 -> 3 equal nonzero singular values after centering
    eye = torch.eye(4, 8)
    assert math.isclose(T.compute_effrank(eye), 3.0, rel_tol=1e-6)
    # Two antipodal unit vectors in R^8 -> rank 1 after centering -> effrank == 1.0
    two = torch.tensor([[1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]])
    assert math.isclose(T.compute_effrank(two), 1.0, rel_tol=1e-6)

    log_dir = os.path.join(str(tmp_path), 'simgcd', 'log', 'b_check')
    argv = [
        '--dataset_name', 'fake', '--batch_size', '16', '--num_workers', '0',
        '--epochs', '4', '--lr', '0.05', '--print_freq', '1000', '--no_tqdm',
        '--seed', '0', '--exact_log_dir', '--exp_root', str(tmp_path), '--exp_name', 'b_check',
        '--kmeans_eval_freq', '2', '--final_kmeans_seeds', '0,1',
        '--warmup_teacher_temp_epochs', '2', '--memax_weight', '2',
        '--head_warmup_epochs', '1', '--bb_ramp_epochs', '2', '--bb_lr_scale', '0.2',
    ]
    log = _run_main(argv, log_dir)
    assert '[MMF] Known Many=' in log

    # B3: eval_history.jsonl
    hist_path = os.path.join(log_dir, 'eval_history.jsonl')
    assert os.path.isfile(hist_path)
    lines = [json.loads(ln) for ln in open(hist_path, encoding='utf-8') if ln.strip()]
    assert len(lines) == 4
    assert [ln['epoch'] for ln in lines] == [0, 1, 2, 3]
    assert [ln['phase'] for ln in lines] == ['frozen', 'ramp', 'full', 'full']
    for ln in lines:
        for field in ('epoch', 'phase', 'mult', 'lr_head', 'lr_bb', 'bb_rel_drift', 'du', 'test'):
            assert field in ln
        for sp in ('du', 'test'):
            for h in ('head', 'global'):
                assert h in ln[sp]
                for mk in ('all', 'old', 'new') + MMF_KEYS:
                    assert mk in ln[sp][h]
    # K-means runs at ep0, ep2 (ep % 2 == 0) and ep3 (last epoch), NOT ep1
    assert 'km_cls' in lines[0]['test'] and 'km_cls' not in lines[1]['test']
    assert 'km_cls' in lines[2]['test'] and 'km_cls' in lines[3]['test']

    # B2 & B4: final_metrics.json
    fm = json.load(open(os.path.join(log_dir, 'final_metrics.json'), encoding='utf-8'))
    assert fm['m1_version'] == 'simgcd-m1-v1'
    assert fm['bb_rel_drift'] is not None and fm['bb_rel_drift'] > 0.0
    assert 'definition' in fm['effrank']
    assert fm['effrank']['du'] > 1.0 and fm['effrank']['test'] > 1.0
    for sp in ('du', 'test'):
        for h in ('head', 'global', 'km_cls'):
            for mk in MMF_KEYS:
                assert mk in fm['splits'][sp][h]

    # B5: final_preds_{split}.npz has cls (float16) and uq
    for sp in ('du', 'test'):
        npz = np.load(os.path.join(log_dir, f'final_preds_{sp}.npz'))
        assert 'cls' in npz and 'uq' in npz
        assert npz['cls'].dtype == np.float16
        assert npz['cls'].shape == (len(npz['targets']), DIM)
        assert npz['uq'].shape == (len(npz['targets']),)


