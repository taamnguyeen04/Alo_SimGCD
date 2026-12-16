"""SimGCD trainer + ProtoTail plug-in (simgcd-fix-v1).

Plain SimGCD path (no --use_parts / --enable_pseudo_labeling / --use_momentum_teacher
/ --xce_weight) is loss-for-loss identical to the official SimGCD train.py.

simgcd-fix-v1 (see HUONG_DAN_AGENT_SIMGCD.md for the why of every item):
  F1  one evaluation protocol for every row: per epoch we log head-argmax
      (model output), global-argmax and, every --kmeans_eval_freq epochs,
      K-means on CLS and on [CLS || part]. --eval_primary picks the number
      used for summaries; it means the same thing with or without parts.
  F2  no model selection on test: test-based early stopping removed, "best"
      lines are labelled ORACLE and the reported numbers are the LAST epoch
      (final_metrics.json, K-means over --final_kmeans_seeds).
  F3  tail-aware capacity loss (BaCon compute_target_capacity +
      compute_dist_adaptive_gate_loss, pi_hat from dist_est.py every
      --est_freq epochs). --ablate_adaptive_capacity turns it off.
  F4  --aux_detach_global / --aux_detach_patches cut the extra Known-class CE
      channels of the auxiliary fused CE; --xce_weight is the dose control
      (extra labeled CE on the global head, no parts).
  F5  known-class prototype EMA runs every epoch >= --proto_ema_start; only
      the novel EMA stops at --novel_ema_end (BaCon behaviour).
  F6  block 11 is no longer in two optimizers (--part_late_lr 0 by default).
  F7  pseudo-labels: decided on test-transform images, re-read with fresh
      augmentation every epoch (ReloadPseudoDataset), state kept on resume.
  F8  device-portable (CPU smoke test), exact log dir option, effective
      config dump, wall-clock budget measured from the start of training.
"""
import argparse
import json
import math
import os
import subprocess
import time
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import SGD, lr_scheduler
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.augmentations import get_transform
from data.get_datasets import get_datasets, get_class_splits
from data.data_utils import MergedDataset

from util.general_utils import AverageMeter, init_experiment
from util.cluster_and_log_utils import MMF_KEYS, log_accs_from_preds, set_args_mmf
from config import exp_root
from model import DINOHead, info_nce_logits, SupConLoss, DistillLoss, ContrastiveLearningViewGenerator, get_params_groups
from lpft import (bb_lr_multiplier, cosine_factor, lpft_active, phase,
                  recipe_name, set_backbone_trainable)
from teacher import _build_teacher, _ema_update_teacher, _teacher_momentum
from pseudo import (CEView, audit_pseudo_samples, build_uq_to_true_label,
                    collect_novel_pseudo_from_unlabeled,
                    collect_pseudo_labels_from_unlabeled,
                    compute_unsupervised_class_scores, count_labeled_per_class,
                    count_pseudo_into, evaluate_train_labeled_per_class_accuracy,
                    log_labeled_distribution, log_pseudo_audit,
                    update_train_loader)

FIX_VERSION = 'simgcd-fix-v1'
M1_VERSION = 'simgcd-m1-v1'
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
EVAL_HEADS = ('head', 'global', 'km_cls', 'km_concat')


def _dev(x):
    return x.to(DEVICE, non_blocking=True)


def _autocast(enabled):
    use = bool(enabled) and DEVICE.type == 'cuda'
    if hasattr(torch, 'amp') and hasattr(torch.amp, 'autocast'):
        return torch.amp.autocast('cuda', dtype=torch.float16, enabled=use)
    return torch.cuda.amp.autocast(enabled=use)


def _make_grad_scaler():
    if hasattr(torch, 'amp') and hasattr(torch.amp, 'GradScaler'):
        return torch.amp.GradScaler('cuda')
    return torch.cuda.amp.GradScaler()


def _has_parts(model):
    return getattr(model, 'part_bank', None) is not None


def _backbone_of(model):
    return model.backbone if hasattr(model, 'backbone') else model[0]


def _projector_of(model):
    return model.projector if hasattr(model, 'projector') else model[1]


def _fmt(r):
    return f'{r[0]:.4f}/{r[1]:.4f}/{r[2]:.4f}'


# ---------------------------------------------------------------------------
# Pillar 2 v2 (EB-Ward / Cap-Ward): Projection-Space EB-FNM + D_U-only EB-Prior
# ---------------------------------------------------------------------------
@torch.no_grad()
def _extract_lab_cls(student, args):
    """Extract L2-normalized CLS features + labels for D_L (test transform)."""
    was_train = student.training
    student.eval()
    use_amp = bool(getattr(args, 'fp16', False))
    use_parts = _has_parts(student)
    feats, tgts = [], []
    for batch in args._lab_test_loader:
        images, label = batch[0], batch[1]
        images = _dev(images)
        with _autocast(use_amp):
            if use_parts:
                _ = student(images)
                cls = student.last_cls
            else:
                cls = student[0](images)
        feats.append(F.normalize(cls.float(), dim=-1).cpu().numpy())
        tgts.append(np.asarray(label.cpu() if torch.is_tensor(label) else label).reshape(-1))
    if was_train:
        student.train()
    return np.concatenate(feats, axis=0), np.concatenate(tgts, axis=0).astype(np.int64)


@torch.no_grad()
def _refresh_eb_v2(student, unlabelled_loader, args, epoch):
    """Refresh Semantic Cap-Ward/EB-Ward cache (uq -> cluster_id) and aligned D_U prior."""
    from ebward_v2 import align_du_counts_to_head, preserve_rng, semantic_eb_ward

    t0 = time.time()
    was_train = student.training
    use_amp = bool(getattr(args, 'fp16', False))
    use_parts = _has_parts(student)
    with preserve_rng():
        student.eval()
        xl, yl = _extract_lab_cls(student, args)
        xu_list, uq_list, prob_list = [], [], []
        for batch in unlabelled_loader:
            images, _label, uq_idx = batch[0], batch[1], batch[2]
            images = _dev(images)
            with _autocast(use_amp):
                if use_parts:
                    _, _ = student(images)
                    cls = student.last_cls
                    logits = student.last_global_logits
                else:
                    cls = student[0](images)
                    _, logits = student[1](cls)
            xu_list.append(F.normalize(cls.float(), dim=-1).cpu().numpy())
            uq_list.append(np.asarray(uq_idx.cpu() if torch.is_tensor(uq_idx) else uq_idx).reshape(-1))
            if epoch > 0:
                prob_list.append((logits.float() / 0.1).softmax(dim=1).cpu().numpy())
        xu = np.concatenate(xu_list, axis=0)
        uq_u = np.concatenate(uq_list, axis=0).astype(np.int64)
        probs_u = np.concatenate(prob_list, axis=0) if prob_list else None

        seed_eb = (int(args.seed) if int(args.seed) >= 0 else 0) + int(epoch)
        res = semantic_eb_ward(
            xu, xl, yl,
            num_classes=args.num_classes,
            num_known=args.num_labeled_classes,
            mode=args.eb_mode,
            kappa=float(args.eb_kappa),
            overcluster_ratio=int(args.eb_overcluster_ratio),
            seed=seed_eb,
            n_init_fine=2,
        )
        sem_u = res['sem_u']
        du_counts = res['du_counts']
        aligned = align_du_counts_to_head(
            sem_u, probs_u, du_counts,
            num_classes=args.num_classes,
            num_known=args.num_labeled_classes,
        )
        uq_to_cid = {int(u): int(c) for u, c in zip(uq_u, sem_u)}
        du_freqs = torch.as_tensor(aligned, dtype=torch.float32, device=DEVICE)

    if was_train:
        student.train()
    K = args.num_labeled_classes
    kn_c, nv_c = aligned[:K], aligned[K:]
    args.logger.info(
        f'[EB-V2 REFRESH ep{epoch}] mode={args.eb_mode} | D_U sum Kn={kn_c.sum():.0f} Nv={nv_c.sum():.0f} | '
        f'Kn min/med/max={kn_c.min():.0f}/{np.median(kn_c):.0f}/{kn_c.max():.0f} | '
        f'Nv min/med/max={nv_c.min():.0f}/{np.median(nv_c):.0f}/{nv_c.max():.0f} | '
        f'aligned_probs={"yes" if probs_u is not None else "init-sort"} ({time.time() - t0:.1f}s)'
    )
    return uq_to_cid, du_freqs


# ---------------------------------------------------------------------------
# Tail-aware capacity (F3)
# ---------------------------------------------------------------------------
def _estimate_pi(student, args, tag):
    from dist_est import dist_est
    from part_modules import compute_target_capacity
    t0 = time.time()
    est = dist_est(_backbone_of(student), args._train_all_test_loader, args, DEVICE).float()
    target = compute_target_capacity(est, args.num_slots)
    NL = args.num_labeled_classes
    args.logger.info(
        f'[TAIL-AWARE] {tag}: pi_hat known min/med/max={est[:NL].min():.0f}/{est[:NL].median():.0f}/'
        f'{est[:NL].max():.0f} novel min/med/max={est[NL:].min():.0f}/{est[NL:].median():.0f}/'
        f'{est[NL:].max():.0f} | M_target mean known={target[:NL].mean():.2f} '
        f'novel={target[NL:].mean():.2f} range=[{target.min():.2f},{target.max():.2f}] '
        f'({time.time() - t0:.1f}s)')
    return est.to(DEVICE), target.to(DEVICE)


@torch.no_grad()
def _compute_bb_rel_drift(bb_params, bb_init):
    """Relative L2 drift ||theta - theta0|| / ||theta0|| over captured backbone params."""
    if not bb_params or bb_init is None or len(bb_params) != len(bb_init):
        return None
    diff_sq = 0.0
    init_sq = 0.0
    for p, p0 in zip(bb_params, bb_init):
        cur = p.detach().float().cpu()
        d = cur - p0
        diff_sq += float(torch.sum(d * d).item())
        init_sq += float(torch.sum(p0 * p0).item())
    if init_sq <= 0.0:
        return None
    return math.sqrt(diff_sq) / math.sqrt(init_sq)


@torch.no_grad()
def _backbone_bit_equal(bb_params, bb_init):
    """Exact bit-for-bit equality check between current backbone fp32 weights and theta0."""
    return len(bb_params) == len(bb_init) and all(
        torch.equal(p.detach().float().cpu(), p0) for p, p0 in zip(bb_params, bb_init)
    )


def build_optimizers(student, args):
    """Main SGD over backbone(block>=grad_from_block)+projector; separate SGD for
    part queries (lr 0.05) and gates (lr 0.01). F6: block 11 is NOT added to the
    part optimizer unless --part_late_lr > 0 (legacy double-step).

    When LP-FT is off: exact 2 groups from get_params_groups(student) (minus part).
    When LP-FT is on: 4 groups [head_reg, head_noreg, bb_reg, bb_noreg] with 'role'.
    Always snapshots trainable backbone parameters onto args._bb_params.
    """
    use_parts = _has_parts(student)
    part_ids = set()
    if use_parts:
        for n, p in student.named_parameters():
            if n.startswith('part_module.') or n.startswith('part_bank.'):
                part_ids.add(id(p))

    backbone = _backbone_of(student)
    bb_params = [p for p in backbone.parameters() if p.requires_grad]
    args._bb_params = bb_params

    if lpft_active(args):
        if not bb_params:
            raise ValueError('LP-FT is active but trainable backbone parameter list is empty '
                             f'(grad_from_block={getattr(args, "grad_from_block", "?")}).')
        bb_ids = {id(p) for p in bb_params}
        head_reg, head_noreg, bb_reg, bb_noreg = [], [], [], []
        for name, param in student.named_parameters():
            if not param.requires_grad or id(param) in part_ids:
                continue
            is_noreg = name.endswith('.bias') or len(param.shape) == 1
            if id(param) in bb_ids:
                (bb_noreg if is_noreg else bb_reg).append(param)
            else:
                (head_noreg if is_noreg else head_reg).append(param)
        params_groups = [
            {'params': head_reg, 'role': 'head'},
            {'params': head_noreg, 'weight_decay': 0., 'role': 'head'},
            {'params': bb_reg, 'role': 'bb'},
            {'params': bb_noreg, 'weight_decay': 0., 'role': 'bb'},
        ]
    else:
        params_groups = get_params_groups(student)
        for g in params_groups:
            g['params'] = [p for p in g['params'] if id(p) not in part_ids]

    optimizer = SGD(params_groups, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    optimizer_part = optimizer_gate = None
    if use_parts:
        optimizer_part = SGD(student.part_module.parameters(), lr=0.05, momentum=0.9, weight_decay=1e-4)
        optimizer_gate = SGD([student.part_bank.gate_logits], lr=0.01, momentum=0.9)
        if float(args.part_late_lr) > 0:
            from backbone_adapter import is_late_block_param
            late_params = [p for n, p in student.backbone.named_parameters()
                           if is_late_block_param(n, 11) and p.requires_grad]
            optimizer_part.add_param_group({'params': late_params, 'lr': float(args.part_late_lr)})
            args.logger.warning(f'[AdaPart] --part_late_lr {args.part_late_lr}: block 11 is stepped by '
                                'TWO optimizers (legacy BaCon port behaviour; fp16 double-unscales it).')
    return optimizer, optimizer_part, optimizer_gate


def build_scheduler(optimizer, args):
    """CosineAnnealingLR when LP-FT is off; per-group LambdaLR when LP-FT is on."""
    if not lpft_active(args):
        return lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 1e-3)
    w = int(getattr(args, 'head_warmup_epochs', 0) or 0)
    r = int(getattr(args, 'bb_ramp_epochs', 0) or 0)
    s = float(getattr(args, 'bb_lr_scale', 1.0))
    total = int(args.epochs)
    lambdas = []
    for g in optimizer.param_groups:
        if g.get('role') == 'bb':
            lambdas.append(lambda ep, _w=w, _r=r, _s=s, _t=total:
                           cosine_factor(ep, _t) * bb_lr_multiplier(ep, _w, _r, _s))
        else:
            lambdas.append(lambda ep, _t=total: cosine_factor(ep, _t))
    return lr_scheduler.LambdaLR(optimizer, lr_lambda=lambdas)


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------
def train(student, train_loader, test_loader, unlabelled_train_loader, args):
    args._train_t0 = time.time()
    use_parts = _has_parts(student)
    set_args_mmf(args, train_loader)

    optimizer, optimizer_part, optimizer_gate = build_optimizers(student, args)
    part_bank = student.part_bank if use_parts else None
    bb_params = getattr(args, '_bb_params', [])

    lpft_on = lpft_active(args)
    lpft_w = int(getattr(args, 'head_warmup_epochs', 0) or 0)
    lpft_r = int(getattr(args, 'bb_ramp_epochs', 0) or 0)
    lpft_s = float(getattr(args, 'bb_lr_scale', 1.0))
    if lpft_on:
        n_tensors = len(bb_params)
        n_params = sum(p.numel() for p in bb_params)
        args.logger.info(
            f'[LPFT] ON recipe={recipe_name(lpft_w, lpft_r, lpft_s)} warmup={lpft_w} ramp={lpft_r} '
            f'bb_lr_scale={lpft_s} | backbone: {n_tensors} tensors / {n_params} params '
            f'(blocks >= {getattr(args, "grad_from_block", 11)})')
    else:
        args.logger.info('[LPFT] OFF')

    fp16_scaler = None
    if args.fp16:
        if DEVICE.type == 'cuda':
            fp16_scaler = _make_grad_scaler()
        else:
            args.logger.warning('[FP16] requested but no CUDA device: running fp32.')

    start_epoch = int(getattr(args, 'start_epoch', 0) or 0)
    resume_state = getattr(args, '_resume_state', None) or {}
    if getattr(args, 'resume', None):
        saved_bb = resume_state.get('bb_init')
        if saved_bb is not None and len(saved_bb) == len(bb_params) and all(
                tuple(t.shape) == tuple(p.shape) for t, p in zip(saved_bb, bb_params)):
            bb_init = [t.detach().float().cpu().clone() for t in saved_bb]
            args.logger.info(f'[RESUME] bb_init restored ({len(bb_init)} tensors).')
        else:
            bb_init = None
            args.logger.info('[RESUME] bb_init not present in checkpoint; drift will log n/a.')
    else:
        bb_init = [p.detach().float().cpu().clone() for p in bb_params] if bb_params else None

    for key, opt in (('optimizer', optimizer), ('optimizer_part', optimizer_part),
                     ('optimizer_gate', optimizer_gate)):
        if opt is not None and resume_state.get(key) is not None:
            try:
                opt.load_state_dict(resume_state[key])
                args.logger.info(f'[RESUME] {key} state restored.')
            except Exception as e:
                args.logger.warning(f'[RESUME] {key} load failed (fresh state): {e}')
    if lpft_on:
        for g in optimizer.param_groups:
            g.setdefault('initial_lr', float(args.lr))

    exp_lr_scheduler = build_scheduler(optimizer, args)
    scheduler_part = scheduler_gate = None
    if use_parts:
        scheduler_part = lr_scheduler.CosineAnnealingLR(optimizer_part, T_max=args.epochs, eta_min=0.05 * 1e-3)
        scheduler_gate = lr_scheduler.CosineAnnealingLR(optimizer_gate, T_max=args.epochs, eta_min=0.01 * 1e-3)
        args.logger.info('[AdaPart] optimizers: part(lr=0.05) + gate(lr=0.01); '
                         f'block-11 extra group: {"ON" if float(args.part_late_lr) > 0 else "OFF"}.')

    if start_epoch > 0:
        for _ in range(start_epoch):
            exp_lr_scheduler.step()
            if scheduler_part is not None:
                scheduler_part.step()
            if scheduler_gate is not None:
                scheduler_gate.step()
        args.logger.info(f'[RESUME] continuing from epoch {start_epoch} (schedulers fast-forwarded).')

    cluster_criterion = DistillLoss(args.warmup_teacher_temp_epochs, args.epochs, args.n_views,
                                    args.warmup_teacher_temp, args.teacher_temp)

    teacher_m0 = float(getattr(args, 'teacher_m0', 0.996))
    teacher = teacher_source_params = None
    if args.use_momentum_teacher:
        teacher, teacher_source_params = _build_teacher(student, args)
        if resume_state.get('teacher') is not None:
            teacher.load_state_dict(resume_state['teacher'])
            args.logger.info('[RESUME] teacher state restored.')
        args.logger.info(f'[TEACHER] Momentum teacher ON (m0={teacher_m0} -> 1.0 cosine).')
    else:
        args.logger.info('[TEACHER] OFF - cluster loss targets = student.detach() (legacy).')

    # F3 tail-aware capacity target
    from part_modules import compute_gate_reg_loss, compute_dist_adaptive_gate_loss
    use_cap = use_parts and not args.ablate_adaptive_capacity
    cap_target = None
    if use_cap:
        _, cap_target = _estimate_pi(student, args, tag=f'estimate at start (ep{start_epoch})')
    elif use_parts:
        args.logger.info('[TAIL-AWARE] OFF (--ablate_adaptive_capacity): gate binarization loss only.')

    # Pseudo-labeling state (F7)
    pseudo_on = bool(args.enable_pseudo_labeling)
    ce_view = CEView(_backbone_of(student), _projector_of(student)) if pseudo_on else None
    pseudo_iteration = 0
    pseudo_samples_added = 0
    used_pseudo_uq_idxs = set()
    all_pseudo_samples = []
    if pseudo_on:
        args.pseudo_events = []
        args.uq2true = build_uq_to_true_label(train_loader.dataset.unlabelled_dataset)
        orig_labeled_counts = {}
        count_labeled_per_class(train_loader.dataset.labelled_dataset, orig_labeled_counts)
        labeled_class_counts = dict(orig_labeled_counts)
        pseudo_added_per_class = {}
        args._novel_iteration = 0
        args._novel_dim_members = {}
        args._novel_prev_dbi = None
        ps = resume_state.get('pseudo_state')
        if ps:
            all_pseudo_samples = list(ps.get('samples', []))
            pseudo_iteration = int(ps.get('pseudo_iteration', 0))
            args._novel_iteration = int(ps.get('novel_iteration', 0))
            args._novel_prev_dbi = ps.get('novel_prev_dbi')
            args._novel_dim_members = {int(k): set(v) for k, v in (ps.get('novel_dim_members') or {}).items()}
            used_pseudo_uq_idxs = set(int(u) for u in ps.get('used', []))
            if all_pseudo_samples:
                train_loader = update_train_loader(train_loader, train_loader.dataset, all_pseudo_samples)
                pseudo_samples_added = len(all_pseudo_samples)
                count_pseudo_into(labeled_class_counts, all_pseudo_samples)
            args.logger.info(f'[RESUME] pseudo state restored: {len(all_pseudo_samples)} samples, '
                             f'iteration {pseudo_iteration}, novel iteration {args._novel_iteration}.')
        args.logger.info(f'[PSEUDO LABELING] Enabled - Mode {args.pseudo_mode} | novel door '
                         f'{"ON" if args.enable_novel_pseudo else "OFF"} | decisions on test-transform images')

    kmeans_seeds_epoch = (0,)
    args._last_bb_rel_drift = None
    eb_v2_on = bool(getattr(args, 'enable_eb_v2', False))
    eb_uq_to_cid = None
    eb_du_freqs = None
    if eb_v2_on:
        from ebward_v2 import du_eb_prior_loss, info_nce_logits_fnm
        args.logger.info(
            f'[EB-V2] Enabled | mode={args.eb_mode} prior={"OFF" if args.eb_no_prior else "ON"} '
            f'(power={args.eb_prior_power}) | fnm={"OFF" if args.eb_no_fnm else "ON"} '
            f'(start_ep={args.eb_fnm_start}) | refresh_freq={args.eb_refresh_freq}'
        )
    hist_path = os.path.join(args.log_dir, 'eval_history.jsonl')
    if start_epoch == 0:
        with open(hist_path, 'w', encoding='utf-8'):
            pass
    for epoch in range(start_epoch, args.epochs):
        t_ep = time.time()
        loss_record = AverageMeter()
        comp = {k: AverageMeter() for k in ('cls', 'cluster', 'supcon', 'con', 'xce', 'aux', 'gate', 'cap', 'eb_fnm')}
        if teacher is not None:
            args._teacher_m = _teacher_momentum(epoch, args.epochs, teacher_m0)

        if eb_v2_on and (
            eb_du_freqs is None
            or (int(args.eb_refresh_freq) > 0 and epoch % int(args.eb_refresh_freq) == 0)
        ):
            eb_uq_to_cid, eb_du_freqs = _refresh_eb_v2(student, unlabelled_train_loader, args, epoch)

        if lpft_on:
            ep_mult = bb_lr_multiplier(epoch, lpft_w, lpft_r, lpft_s)
            ep_phase = phase(ep_mult, lpft_s)
            n_trainable = set_backbone_trainable(bb_params, ep_mult > 0.0)
            lr_head = float(optimizer.param_groups[0]['lr'])
            lr_bb = float(next(g['lr'] for g in optimizer.param_groups if g.get('role') == 'bb'))
            args.logger.info(
                f'[LPFT] ep{epoch} phase={ep_phase} mult={ep_mult:.4f} '
                f'lr_head={lr_head:.6f} lr_bb={lr_bb:.6f} bb_trainable_tensors={n_trainable}')
        else:
            ep_mult = 1.0
            ep_phase = 'off'
            lr_head = float(optimizer.param_groups[0]['lr'])
            lr_bb = lr_head

        student.train()
        for batch_idx, batch in enumerate(train_loader):
            images, class_labels, uq_idxs, mask_lab = batch
            mask_lab = mask_lab[:, 0]
            class_labels, mask_lab = _dev(class_labels), _dev(mask_lab).bool()
            images = _dev(torch.cat(images, dim=0))

            with _autocast(fp16_scaler is not None):
                _teacher_warm = int(getattr(args, 'teacher_warmup_epoch', 0) or 0)
                _run_teacher = teacher is not None and epoch >= _teacher_warm
                _share_prefix = (_run_teacher and (not args.teacher_fused)
                                 and int(getattr(args, 'grad_from_block', 0) or 0) > 0)
                if _share_prefix:
                    from backbone_adapter import (forward_frozen_prefix,
                                                  forward_blocks_from,
                                                  split_cls_patches)
                    with torch.no_grad():
                        frozen_x = forward_frozen_prefix(_backbone_of(student), images, args.grad_from_block)
                    if use_parts:
                        student_proj, student_out = student(images, frozen_tokens=frozen_x,
                                                            grad_from_block=args.grad_from_block)
                    else:
                        s_tok = student[0].norm(forward_blocks_from(frozen_x, student[0], args.grad_from_block))
                        s_cls, _ = split_cls_patches(s_tok, student[0])
                        student_proj, student_out = student[1](s_cls)
                    # Native SimGCD losses always run on the GLOBAL logits.
                    native_out = student.last_global_logits if use_parts else student_out
                    with torch.no_grad():
                        t_tok = teacher[0].norm(forward_blocks_from(frozen_x, teacher[0], args.grad_from_block))
                        t_cls, _ = split_cls_patches(t_tok, teacher[0])
                        _, teacher_out = teacher[1](t_cls)
                else:
                    student_proj, student_out = student(images)
                    # Native SimGCD losses always run on the GLOBAL logits.
                    native_out = student.last_global_logits if use_parts else student_out
                    if _run_teacher:
                        with torch.no_grad():
                            _, teacher_out = teacher(images)
                    else:
                        teacher_out = native_out.detach()

            # Upcast forward outputs to fp32 so low-temp softmax, me_max_loss, and SupCon run in exact fp32
            # (matches BaCon AMP design; prevents fp16 rounding drift while preserving full Tensor Core speed).
            student_proj = student_proj.float()
            student_out = student_out.float()
            native_out = native_out.float()
            teacher_out = teacher_out.float()

            # clustering, sup
            sup_logits = torch.cat([f[mask_lab] for f in (native_out / 0.1).chunk(2)], dim=0)
            sup_labels = torch.cat([class_labels[mask_lab] for _ in range(2)], dim=0)
            cls_loss = nn.CrossEntropyLoss()(sup_logits, sup_labels)

            # clustering, unsup
            cluster_loss = cluster_criterion(native_out, teacher_out, epoch)
            if eb_v2_on and (not args.eb_no_prior) and eb_du_freqs is not None:
                me_max_loss = du_eb_prior_loss(
                    native_out, mask_lab, eb_du_freqs,
                    num_views=args.n_views, temperature=0.1, power=float(args.eb_prior_power),
                )
            else:
                avg_probs = (native_out / 0.1).softmax(dim=1).mean(dim=0)
                me_max_loss = - torch.sum(torch.log(avg_probs**(-avg_probs))) + math.log(float(len(avg_probs)))
            cluster_loss += args.memax_weight * me_max_loss

            # represent learning, unsup
            if (
                eb_v2_on
                and (not args.eb_no_fnm)
                and epoch >= int(args.eb_fnm_start)
                and eb_uq_to_cid is not None
            ):
                uq_list = uq_idxs.cpu().tolist() if torch.is_tensor(uq_idxs) else list(uq_idxs)
                ml_cpu = mask_lab.cpu().tolist()
                cl_cpu = class_labels.cpu().tolist()
                cid_list = [
                    int(cl_cpu[i]) if ml_cpu[i] else eb_uq_to_cid.get(int(uq_list[i]), -1)
                    for i in range(len(uq_list))
                ]
                batch_cid = torch.tensor(cid_list, dtype=torch.long, device=DEVICE)
                contrastive_logits, contrastive_labels, fnm_frac = info_nce_logits_fnm(
                    features=student_proj,
                    cluster_ids=batch_cid,
                    labeled_mask=mask_lab,
                    known_targets=class_labels,
                    n_views=args.n_views,
                    temperature=1.0,
                    device=DEVICE,
                )
                comp['eb_fnm'].update(fnm_frac)
            else:
                contrastive_logits, contrastive_labels = info_nce_logits(features=student_proj, device=DEVICE)
            contrastive_loss = torch.nn.CrossEntropyLoss()(contrastive_logits, contrastive_labels)

            # representation learning, sup
            student_proj = torch.cat([f[mask_lab].unsqueeze(1) for f in student_proj.chunk(2)], dim=1)
            student_proj = torch.nn.functional.normalize(student_proj, dim=-1)
            sup_con_labels = class_labels[mask_lab]
            sup_con_loss = SupConLoss()(student_proj, labels=sup_con_labels)

            pstr = ''
            pstr += f'cls_loss: {cls_loss.item():.4f} '
            pstr += f'cluster_loss: {cluster_loss.item():.4f} '
            pstr += f'sup_con_loss: {sup_con_loss.item():.4f} '
            pstr += f'contrastive_loss: {contrastive_loss.item():.4f} '

            loss = 0
            loss += (1 - args.sup_weight) * cluster_loss + args.sup_weight * cls_loss
            loss += (1 - args.sup_weight) * contrastive_loss + args.sup_weight * sup_con_loss
            comp['cls'].update(cls_loss.item())
            comp['cluster'].update(cluster_loss.item())
            comp['supcon'].update(sup_con_loss.item())
            comp['con'].update(contrastive_loss.item())

            # F4 dose control: extra labeled CE on the global head, no parts.
            if args.xce_weight > 0:
                loss = loss + args.xce_weight * cls_loss
                comp['xce'].update(cls_loss.item())
                pstr += f'xce: {cls_loss.item():.4f} '

            if use_parts:
                aux_logits = torch.cat([f[mask_lab] for f in (student_out / 0.1).chunk(2)], dim=0)
                aux_loss = nn.CrossEntropyLoss()(aux_logits, sup_labels)
                loss = loss + args.aux_weight * aux_loss
                comp['aux'].update(aux_loss.item())
                pstr += f'aux_fused: {aux_loss.item():.4f} '

                a = part_bank.get_gates()
                loss_gate, _, _ = compute_gate_reg_loss(a)
                loss = loss + 0.05 * loss_gate
                comp['gate'].update(loss_gate.item())
                pstr += f'gate: {loss_gate.item():.4f} '
                if use_cap and cap_target is not None:
                    loss_cap = compute_dist_adaptive_gate_loss(a, cap_target)
                    loss = loss + args.cap_weight * loss_cap
                    comp['cap'].update(loss_cap.item())
                    pstr += f'cap: {loss_cap.item():.4f} '

            loss_record.update(loss.item(), class_labels.size(0))
            optimizer.zero_grad(set_to_none=True)
            if optimizer_part is not None:
                optimizer_part.zero_grad(set_to_none=True)
            if optimizer_gate is not None:
                optimizer_gate.zero_grad(set_to_none=True)
            if fp16_scaler is None:
                loss.backward()
                optimizer.step()
                if optimizer_part is not None:
                    optimizer_part.step()
                if optimizer_gate is not None:
                    optimizer_gate.step()
            else:
                fp16_scaler.scale(loss).backward()
                fp16_scaler.step(optimizer)
                if optimizer_part is not None:
                    fp16_scaler.step(optimizer_part)
                if optimizer_gate is not None:
                    fp16_scaler.step(optimizer_gate)
                fp16_scaler.update()

            if teacher is not None:
                _ema_update_teacher(teacher.parameters(), teacher_source_params, args._teacher_m)

            # F5 prototype EMA: known every epoch >= start; novel only in [start, novel_ema_end].
            ema_start = min(int(args.proto_ema_start), args.epochs - 1)
            if use_parts and epoch >= ema_start:
                with torch.no_grad():
                    B_view = class_labels.size(0)
                    r_v0 = student.last_r_norm[:B_view].float()
                    if mask_lab.sum() > 0:
                        part_bank.update_ema(r_v0[mask_lab], class_labels[mask_lab])
                    if epoch <= int(args.novel_ema_end) and (not mask_lab.all()) \
                            and not args.ablate_confidence:
                        f0 = native_out.detach().chunk(2)[0].float()
                        novel_mask = ~mask_lab
                        pseudo_pred = f0[novel_mask].argmax(dim=-1)
                        w = torch.softmax(f0[novel_mask] / args.tau_c, dim=-1).max(dim=-1)[0]
                        part_bank.update_ema_novel(r_v0[novel_mask], pseudo_pred, w)

            if batch_idx % args.print_freq == 0:
                args.logger.info('Epoch: [{}][{}/{}]\t loss {:.5f}\t {}'
                                 .format(epoch, batch_idx, len(train_loader), loss.item(), pstr))

        comp_str = ' '.join(f'{k}={m.avg:.4f}' for k, m in comp.items() if m.count > 0)
        args.logger.info(f'Train Epoch: {epoch} Avg Loss: {loss_record.avg:.4f} | {comp_str} | '
                         f'lr {optimizer.param_groups[0]["lr"]:.5f} | {time.time() - t_ep:.0f}s')

        bb_rel_drift = _compute_bb_rel_drift(bb_params, bb_init)
        args._last_bb_rel_drift = bb_rel_drift
        drift_str = f'{bb_rel_drift:.6f}' if bb_rel_drift is not None else 'n/a'
        args.logger.info(f'[DRIFT] ep{epoch} bb_rel_drift={drift_str}')

        if lpft_on and bb_init is not None:
            if lpft_w > 0 and epoch < lpft_w:
                if not _backbone_bit_equal(bb_params, bb_init):
                    raise RuntimeError('backbone moved during head warmup')
            elif epoch == lpft_w:
                if _backbone_bit_equal(bb_params, bb_init):
                    raise RuntimeError('backbone did not unfreeze')

        # ---------------- evaluation (F1) ----------------
        kf = int(args.kmeans_eval_freq)
        ef = int(getattr(args, 'eval_freq', 1) or 1)
        do_km = kf > 0 and (epoch % kf == 0 or epoch == args.epochs - 1)
        do_eval = (ef > 0 and epoch % ef == 0) or (epoch == args.epochs - 1) or do_km
        if do_eval:
            args.logger.info('Testing on unlabelled examples in the training data...')
            res_u, out_u = test(student, unlabelled_train_loader, epoch, 'Train ACC Unlabelled', args,
                                kmeans=do_km, kmeans_seeds=kmeans_seeds_epoch, return_preds=True)
            args.logger.info('Testing on disjoint test set...')
            res_t, out_t = test(student, test_loader, epoch, 'Test ACC', args,
                                kmeans=do_km, kmeans_seeds=kmeans_seeds_epoch, return_preds=True)
            h_u, h_t = res_u['head'], res_t['head']
            args.logger.info('Train Accuracies: All {:.4f} | Old {:.4f} | New {:.4f}'.format(*h_u[:3]))
            args.logger.info('Test Accuracies: All {:.4f} | Old {:.4f} | New {:.4f}'.format(*h_t[:3]))
            for split, res in (('D_U ', res_u), ('Test', res_t)):
                args.logger.info(f'[EVAL ep{epoch}] {split} ' + ' | '.join(
                    f'{k} {_fmt(res[k])}' for k in EVAL_HEADS if k in res)
                    + f'  (primary={args.eval_primary})')

            hist_rec = {
                'epoch': epoch,
                'phase': ep_phase,
                'mult': float(ep_mult),
                'lr_head': float(lr_head),
                'lr_bb': float(lr_bb),
                'bb_rel_drift': bb_rel_drift,
                'du': _pack_eval_block(res_u, out_u.get('mmf')),
                'test': _pack_eval_block(res_t, out_t.get('mmf')),
            }
            with open(hist_path, 'a', encoding='utf-8') as hf:
                hf.write(json.dumps(hist_rec) + '\n')

            # F2: oracle tracking only (selected on test/D_U labels -> never report).
            prim = args.eval_primary
            for split, res, key in (('D_U', res_u, '_oracle_du'), ('Test', res_t, '_oracle_test')):
                if prim not in res:
                    continue
                best = getattr(args, key, None)
                if best is None or res[prim][0] > best[1][0]:
                    setattr(args, key, (epoch, res[prim]))
                    args.logger.info(f'[ORACLE-BEST {split}] {prim} {_fmt(res[prim])} at ep{epoch} '
                                     '(chosen with labels -> diagnostics only, DO NOT REPORT)')
                    if args.save_best_ckpt and split == 'Test':
                        torch.save({'model': student.state_dict(), 'epoch': epoch + 1},
                                   args.model_path + '.oracle_test.pt')

        if use_parts and (epoch % 10 == 0 or epoch == args.epochs - 1):
            with torch.no_grad():
                _g = part_bank.get_gates()
                msg = (f'[AdaPart] gates: mean={_g.mean().item():.3f} max={_g.max().item():.3f} '
                       f'frac_open(>0.5)={(_g > 0.5).float().mean().item():.3f} '
                       f'active_slots_per_class~={_g.sum(dim=-1).mean().item():.2f}')
                if cap_target is not None:
                    gs = _g.sum(dim=-1)
                    NL = args.num_labeled_classes
                    msg += (f' | gate_sum known={gs[:NL].mean().item():.2f} novel={gs[NL:].mean().item():.2f}'
                            f' corr(gate_sum, M_target)={np.corrcoef(gs.cpu().numpy(), cap_target.cpu().numpy())[0, 1]:.3f}')
                args.logger.info(msg)

        # F3: re-estimate pi_hat every est_freq epochs (BaCon schedule)
        if use_cap and (epoch + 1) % int(args.est_freq) == 0 and epoch < args.epochs - 1:
            _, cap_target = _estimate_pi(student, args, tag=f'after ep{epoch}')

        # ---------------- pseudo labeling (F7) ----------------
        if pseudo_on and args.pseudo_update_freq > 0:
            args.current_epoch = epoch
            warmup = args.pseudo_warmup_epoch
            should_update = (epoch >= warmup) and ((epoch - warmup) % args.pseudo_update_freq == 0)
            if should_update and pseudo_iteration < args.max_pseudo_iterations:
                pseudo_iteration += 1
                args._novel_gate_summary = None
                args.logger.info('\n' + '=' * 60)
                args.logger.info(f'[PSEUDO LABELING] Iteration {pseudo_iteration}')
                args.logger.info('=' * 60)
                unlab_loader = unlabelled_train_loader          # test transform
                lab_loader = args._lab_test_loader              # original labeled, test transform
                target_class = None
                args._mode3_skip = False
                if args.pseudo_mode == 1:
                    train_stats = evaluate_train_labeled_per_class_accuracy(
                        ce_view, lab_loader, args.num_labeled_classes)
                    best_class = max(train_stats.keys(), key=lambda c: train_stats[c]['acc'])
                    n_ties = sum(1 for c in train_stats
                                 if train_stats[c]['acc'] == train_stats[best_class]['acc'])
                    args.logger.info(f"[MODE 1] Best train class: {best_class} "
                                     f"(train-acc: {train_stats[best_class]['acc']:.3f}, "
                                     f"{n_ties} classes tied at that acc)")
                    target_class = best_class
                elif args.pseudo_mode == 3:
                    from pseudo import _resolve_conf_bar
                    bar = _resolve_conf_bar(args)
                    best_class, scores, details, cstats = compute_unsupervised_class_scores(
                        ce_view, unlab_loader, args.num_labeled_classes,
                        conf_bar=bar, min_hi=getattr(args, 'pseudo_min_hi', 10))
                    args.logger.info(f"[MODE 3] Unlabeled conf: p50={cstats['p50']:.3f} "
                                     f"p90={cstats['p90']:.3f} max={cstats['max']:.3f} (bar={bar:.4f})")
                    if best_class is None:
                        args.logger.info('[MODE 3] SKIP iteration: model not confident enough yet.')
                        args._mode3_skip = True
                    else:
                        d = details[best_class]
                        args.logger.info(f"[MODE 3] Best count class: {best_class} (n_hi: {d['n_hi']}, n: {d['n']})")
                        target_class = best_class
                elif args.pseudo_mode == 0:
                    args.logger.info('[MODE 0] Known door OFF — novel-only run.')
                else:
                    args.logger.info(f'[MODE 2] Threshold: {args.confidence_threshold}')

                if args.pseudo_mode == 0 or (args.pseudo_mode == 3 and args._mode3_skip):
                    new_pseudo, newly_used = [], set()
                else:
                    new_pseudo, newly_used = collect_pseudo_labels_from_unlabeled(
                        ce_view, unlab_loader, mode=args.pseudo_mode,
                        target_class=target_class,
                        max_samples=args.max_samples_per_class,
                        threshold=getattr(args, 'confidence_threshold', 0.9),
                        used_uq_idxs=used_pseudo_uq_idxs,
                        top_ratio=getattr(args, 'pseudo_top_ratio', 0.8),
                        max_label=args.num_labeled_classes if args.pseudo_mode == 2 else None)
                used_pseudo_uq_idxs |= newly_used

                new_novel_pseudo = []
                if args.enable_novel_pseudo:
                    n_warm, n_freq, n_max = args.novel_warmup_epoch, args.novel_update_freq, args.max_novel_iterations
                    if epoch >= n_warm and ((epoch - n_warm) % n_freq == 0) and args._novel_iteration < n_max:
                        args._novel_iteration += 1
                        args.logger.info(f'[NOVEL-PSEUDO] Iteration {args._novel_iteration} (epoch {epoch})')
                        new_novel_pseudo = collect_novel_pseudo_from_unlabeled(
                            ce_view, ce_view.backbone, unlab_loader, lab_loader, args,
                            used_uq_idxs=used_pseudo_uq_idxs)
                        used_pseudo_uq_idxs |= {s['uq_idx'] for s in new_novel_pseudo}
                if new_novel_pseudo:
                    args.logger.info(f'Collected {len(new_novel_pseudo)} NOVEL pseudo samples (+{len(new_pseudo)} known)')
                    new_pseudo = new_pseudo + new_novel_pseudo

                audit = audit_pseudo_samples(new_pseudo, args.uq2true, num_labeled=args.num_labeled_classes)
                log_pseudo_audit(audit, pseudo_iteration, target_class, args)
                if new_pseudo:
                    train_loader = update_train_loader(train_loader, train_loader.dataset, new_pseudo)
                    all_pseudo_samples.extend({'label': int(s['label']), 'uq_idx': int(s['uq_idx']),
                                               'confidence': float(s.get('confidence', float('nan')))}
                                              for s in new_pseudo)
                    pseudo_samples_added += len(new_pseudo)
                    for s in new_pseudo:
                        pseudo_added_per_class[s['label']] = pseudo_added_per_class.get(s['label'], 0) + 1
                    count_pseudo_into(labeled_class_counts, new_pseudo)
                    log_labeled_distribution(orig_labeled_counts, labeled_class_counts,
                                             pseudo_added_per_class, args)
                    args.pseudo_events.append({
                        'iteration': pseudo_iteration, 'epoch': epoch,
                        'n_selected': len(new_pseudo), **audit,
                        'novel_gate': getattr(args, '_novel_gate_summary', None),
                        'pseudo_samples_total': pseudo_samples_added,
                    })
                    args.logger.info(f'Total pseudo samples added: {pseudo_samples_added}')
                    args.logger.info('=' * 60 + '\n')

        exp_lr_scheduler.step()
        if scheduler_part is not None:
            scheduler_part.step()
        if scheduler_gate is not None:
            scheduler_gate.step()

        hit_budget = (args.max_hours > 0 and epoch < args.epochs - 1
                      and time.time() - args._train_t0 > args.max_hours * 3600)
        sf = int(getattr(args, 'save_freq', 1) or 1)
        if hit_budget or epoch == args.epochs - 1 or (sf > 0 and (epoch + 1) % sf == 0):
            save_dict = {
                'model': student.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch + 1,
                'fix_version': FIX_VERSION,
                'm1_version': M1_VERSION,
            }
            if bb_init is not None:
                save_dict['bb_init'] = bb_init
            if optimizer_part is not None:
                save_dict['optimizer_part'] = optimizer_part.state_dict()
                save_dict['optimizer_gate'] = optimizer_gate.state_dict()
            if teacher is not None:
                save_dict['teacher'] = teacher.state_dict()
            if pseudo_on:
                save_dict['pseudo_state'] = {
                    'samples': all_pseudo_samples, 'pseudo_iteration': pseudo_iteration,
                    'novel_iteration': args._novel_iteration, 'novel_prev_dbi': args._novel_prev_dbi,
                    'novel_dim_members': {int(k): sorted(int(u) for u in v)
                                          for k, v in (args._novel_dim_members or {}).items()},
                    'used': sorted(int(u) for u in used_pseudo_uq_idxs)}
            torch.save(save_dict, args.model_path)
            args.logger.info('model saved to {}.'.format(args.model_path))
        snaps = getattr(args, '_snapshot_epochs', set())
        if (epoch + 1) in snaps:
            torch.save({'model': student.state_dict(), 'epoch': epoch + 1, 'fix_version': FIX_VERSION},
                       args.model_path.replace('.pt', f'.snap_ep{epoch + 1:03d}.pt'))

        if hit_budget:
            args.logger.info(f'Time budget reached ({args.max_hours:.2f}h) — stopping at epoch {epoch} '
                             '(resumable with --resume <model.pt>). Run is INCOMPLETE: no final metrics.')
            return student

    for split, key in (('D_U', '_oracle_du'), ('Test', '_oracle_test')):
        best = getattr(args, key, None)
        if best is not None:
            args.logger.info(f'[ORACLE-BEST {split}] {args.eval_primary} {_fmt(best[1])} at ep{best[0]} '
                             '-- selected with labels, DO NOT REPORT')
    final_eval(student, test_loader, unlabelled_train_loader, args)
    return student


# ---------------------------------------------------------------------------
# Evaluation (F1 + B1-B5)
# ---------------------------------------------------------------------------
EFFRANK_DEFINITION = (
    'exp(-sum(p * log(p))) where p = sigma / sum(sigma), '
    'sigma = torch.linalg.svdvals(Z - mean(Z, dim=0)), Z = L2_normalize(CLS)'
)


@torch.no_grad()
def compute_effrank(cls_features):
    """Roy-Vetterli effective rank of mean-centered L2-normalized CLS features."""
    z = F.normalize(torch.as_tensor(cls_features, dtype=torch.float64), dim=-1)
    zc = z - z.mean(dim=0, keepdim=True)
    sigma = torch.linalg.svdvals(zc)
    total = sigma.sum()
    if float(total.item()) <= 0.0:
        return 0.0
    p = sigma / total
    p = p[p > 0]
    return float(torch.exp(-(p * torch.log(p)).sum()).item())


def _pack_eval_block(res, mmf_map=None):
    block = {}
    for k in EVAL_HEADS:
        if k not in res:
            continue
        r = res[k]
        entry = {'all': r[0], 'old': r[1], 'new': r[2], 'nmi': r[3], 'ari': r[4]}
        m = mmf_map.get(k) if mmf_map else None
        if m:
            entry.update(m)
        block[k] = entry
    return block


def _kmeans_eval(feats, targets, mask, seeds, save_name, epoch, args):
    from sklearn.cluster import KMeans
    per_seed, mmf_list, preds0 = [], [], None
    for s in seeds:
        km = KMeans(n_clusters=args.num_classes, random_state=int(s), n_init=10).fit(feats)
        r, mmf = log_accs_from_preds(y_true=targets, y_pred=km.labels_, mask=mask, T=epoch,
                                     eval_funcs=args.eval_funcs, save_name=f'{save_name} seed{s}',
                                     print_output=(len(seeds) == 1), args=args, return_mmf=True)
        per_seed.append(r)
        mmf_list.append(mmf)
        if preds0 is None:
            preds0 = km.labels_.copy()
    arr = np.array([[x if x is not None else np.nan for x in r] for r in per_seed], dtype=float)
    mean = tuple(np.nanmean(arr, axis=0).tolist())
    std = tuple(np.nanstd(arr, axis=0).tolist())
    mmf_mean = None
    valid_mmf = [m for m in mmf_list if m is not None]
    if valid_mmf:
        mmf_mean = {}
        for mk in MMF_KEYS:
            vals = [m[mk] for m in valid_mmf if m.get(mk) is not None]
            mmf_mean[mk] = float(np.mean(vals)) if vals else None
    if len(seeds) > 1:
        args.logger.info(f'Epoch {epoch}, {save_name} ({len(seeds)} seeds): All {mean[0]:.4f}±{std[0]:.4f} | '
                         f'Old {mean[1]:.4f}±{std[1]:.4f} | New {mean[2]:.4f}±{std[2]:.4f}')
    return mean, std, per_seed, preds0, mmf_mean


@torch.no_grad()
def test(model, test_loader, epoch, save_name, args, kmeans=False, kmeans_seeds=(0,), return_preds=False):
    """Returns {'head','global'[, 'km_cls'][, 'km_concat']} -> (all, old, new, nmi, ari).

    head   = argmax of the model output (fused logits with parts, global without)
    global = argmax of the projector (SimGCD classifier) logits
    km_cls = K-means on L2-normalized CLS features (same for every model)
    km_concat = K-means on norm([CLS || gate-weighted slot pool]) (parts only)
    """
    model.eval()
    use_parts = _has_parts(model)
    num_lab = len(args.train_classes)
    head_p, glob_p, tgt, uqs, cls_f, cat_f = [], [], [], [], [], []
    use_amp = bool(getattr(args, 'fp16', False))
    for images, label, uq_idx in tqdm(test_loader, disable=not getattr(args, 'tqdm', True)):
        images = _dev(images)
        with _autocast(use_amp):
            if use_parts:
                _, logits = model(images)
                glob = model.last_global_logits
                cls = model.last_cls
            else:
                cls = model[0](images)
                _, logits = model[1](cls)
                glob = logits
        logits = logits.float()
        glob = glob.float()
        head_p.append(logits.argmax(1).cpu().numpy())
        glob_p.append(glob.argmax(1).cpu().numpy())
        tgt.append(np.asarray(label.cpu() if torch.is_tensor(label) else label).reshape(-1))
        uqs.append(np.asarray(uq_idx.cpu() if torch.is_tensor(uq_idx) else uq_idx).reshape(-1))
        if kmeans:
            cls_n = F.normalize(cls.float(), dim=-1)
            cls_f.append(cls_n.cpu())
            if use_parts:
                a = torch.sigmoid(model.part_bank.gate_logits).mean(dim=0)
                r_pool = (model.last_r_norm.float() * a.view(1, -1, 1)).sum(dim=1)
                cat_f.append(F.normalize(torch.cat([cls_n, F.normalize(r_pool, dim=-1)], dim=-1), dim=-1).cpu())

    targets = np.concatenate(tgt).astype(int)
    uq_arr = np.concatenate(uqs)
    mask = targets < num_lab
    head_p, glob_p = np.concatenate(head_p), np.concatenate(glob_p)
    r_head, mmf_head = log_accs_from_preds(y_true=targets, y_pred=head_p, mask=mask, T=epoch,
                                           eval_funcs=args.eval_funcs, save_name=save_name,
                                           args=args, return_mmf=True)
    res = {'head': r_head}
    mmf_map = {'head': mmf_head}
    if use_parts:
        r_glob, mmf_glob = log_accs_from_preds(y_true=targets, y_pred=glob_p, mask=mask, T=epoch,
                                               eval_funcs=args.eval_funcs,
                                               save_name=f'{save_name} global-argmax',
                                               args=args, return_mmf=True)
        res['global'] = r_glob
        mmf_map['global'] = mmf_glob
    else:
        res['global'] = res['head']
        mmf_map['global'] = mmf_head
    out = {'targets': targets, 'mask': mask, 'head': head_p, 'global': glob_p,
           'uq': uq_arr, 'km_detail': {}, 'mmf': mmf_map}
    if kmeans:
        cls_mat = torch.cat(cls_f) if cls_f else None
        if cls_mat is not None:
            out['cls'] = cls_mat.numpy().astype(np.float16)
            out['cls_fp32'] = cls_mat
        for key, feats in (('km_cls', cls_f), ('km_concat', cat_f)):
            if not feats:
                continue
            mat = cls_mat if key == 'km_cls' else torch.cat(feats)
            mean, std, per_seed, p0, mmf_km = _kmeans_eval(
                mat.numpy(), targets, mask, kmeans_seeds,
                f'{save_name} {key.replace("_", "-")}', epoch, args)
            res[key] = mean
            mmf_map[key] = mmf_km
            out[key] = p0
            out['km_detail'][key] = {'mean': mean, 'std': std, 'per_seed': per_seed,
                                     'seeds': [int(s) for s in kmeans_seeds]}
    return (res, out) if return_preds else res


def final_eval(student, test_loader, unlabelled_train_loader, args):
    seeds = [int(s) for s in str(args.final_kmeans_seeds).split(',') if s.strip() != '']
    ep = args.epochs - 1
    summary = {'fix_version': FIX_VERSION, 'm1_version': M1_VERSION, 'epoch': ep,
               'eval_primary': args.eval_primary, 'kmeans_seeds': seeds,
               'bb_rel_drift': getattr(args, '_last_bb_rel_drift', None),
               'effrank': {'definition': EFFRANK_DEFINITION},
               'note': 'last-epoch numbers: these are the ones to report',
               'splits': {}}
    args.logger.info('=' * 70)
    args.logger.info(f'[FINAL] last epoch {ep}: head/global argmax + K-means over seeds {seeds}')
    cls_splits = {}
    for split, loader in (('du', unlabelled_train_loader), ('test', test_loader)):
        res, out = test(student, loader, ep, f'FINAL {split}', args, kmeans=True,
                        kmeans_seeds=seeds, return_preds=True)
        block = _pack_eval_block(res, out.get('mmf'))
        for k in EVAL_HEADS:
            if k in out['km_detail'] and k in block:
                d = out['km_detail'][k]
                block[k].update({'all_std': d['std'][0], 'old_std': d['std'][1], 'new_std': d['std'][2],
                                 'per_seed_all': [x[0] for x in d['per_seed']]})
        summary['splits'][split] = block
        if out.get('cls_fp32') is not None:
            summary['effrank'][split] = compute_effrank(out['cls_fp32'])
            cls_splits[split] = (out['cls_fp32'].numpy(), out['targets'])
        np.savez_compressed(os.path.join(args.log_dir, f'final_preds_{split}.npz'),
                            **{k: v for k, v in out.items() if isinstance(v, np.ndarray)})
        args.logger.info(f'[FINAL — REPORT] {split}: ' + ' | '.join(
            f'{k} {_fmt(res[k])}' for k in EVAL_HEADS if k in res))
    if 'du' in summary['effrank'] and 'test' in summary['effrank']:
        args.logger.info(f'[FINAL — EFFRANK] du={summary["effrank"]["du"]:.4f} | '
                         f'test={summary["effrank"]["test"]:.4f}')
    if (getattr(args, 'enable_eb_v2', False) or getattr(args, 'eb_final_eval', False)) and cls_splits:
        from ebward_v2 import eval_pillar1_split
        xl_fin, yl_fin = _extract_lab_cls(student, args)
        p1_seeds = tuple(seeds[:3]) if len(seeds) >= 3 else tuple(seeds)
        summary['pillar1'] = {}
        def _p1_eval_fn(yt, yp, mk):
            r = log_accs_from_preds(y_true=yt, y_pred=yp, mask=mk, T=ep,
                                    eval_funcs=args.eval_funcs, print_output=False, args=args)
            return r[0], r[1], r[2]
        for split, (xf, yf) in cls_splits.items():
            p1 = eval_pillar1_split(
                xf, yf, xl_fin, yl_fin,
                args.num_classes, args.num_labeled_classes,
                _p1_eval_fn, seeds=p1_seeds,
            )
            summary['pillar1'][split] = p1
            k10 = p1['knn10']
            cw, ew, wd = p1['cap_ward'], p1['eb_ward'], p1['ward']
            args.logger.info(
                f'[FINAL — PILLAR1] {split}: 10NN={k10["all"]:.2f} ({k10["old"]:.2f}/{k10["new"]:.2f}) | '
                f'CapWard={cw["all"]:.2f}±{cw["all_std"]:.2f} ({cw["old"]:.2f}/{cw["new"]:.2f}, Leak={cw["leak"]:.1f}%) | '
                f'EBWard={ew["all"]:.2f}±{ew["all_std"]:.2f} ({ew["old"]:.2f}/{ew["new"]:.2f}, Leak={ew["leak"]:.1f}%) | '
                f'Ward={wd["all"]:.2f}±{wd["all_std"]:.2f} ({wd["old"]:.2f}/{wd["new"]:.2f}, Leak={wd["leak"]:.1f}%)'
            )
    with open(os.path.join(args.log_dir, 'final_metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    args.logger.info(f'[FINAL] written {os.path.join(args.log_dir, "final_metrics.json")}')
    args.logger.info('=' * 70)
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser():
    parser = argparse.ArgumentParser(description='cluster', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--batch_size', default=128, type=int)
    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument('--eval_funcs', nargs='+', help='Which eval functions to use (v2, v2b)', default=['v2'])

    parser.add_argument('--warmup_model_dir', type=str, default=None)
    parser.add_argument('--dataset_name', type=str, default='scars',
                        help='options: cifar10, cifar100, imagenet_100, cub, scars, aircraft, herbarium_19, rp2k')
    parser.add_argument('--imb_ratio', type=int, default=None,
                        help='Precomputed BaCon long-tail split (data_uq_idxs_bacon). Only cub and scars '
                             'support it; any other dataset raises instead of silently training balanced.')
    parser.add_argument('--prop_train_labels', type=float, default=0.5)
    parser.add_argument('--use_ssb_splits', action='store_true', default=True)

    parser.add_argument('--grad_from_block', type=int, default=11)
    parser.add_argument('--seed', type=int, default=-1, help='-1 = legacy unseeded (not reproducible)')
    parser.add_argument('--early_stop_patience', type=int, default=0,
                        help='REMOVED in simgcd-fix-v1 (was early stopping on TEST). Must stay 0.')
    parser.add_argument('--max_hours', type=float, default=0,
                        help='Wall-clock budget from the start of training; stop after the epoch save. 0 = off.')
    parser.add_argument('--gate_init', type=float, default=-1.0)
    parser.add_argument('--backbone', type=str, default='dinov2_vitb14',
                        choices=['dino_vitb16', 'dinov2_vitb14', 'dinov2_vitb14_reg'])
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--gamma', type=float, default=0.1)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--epochs', default=200, type=int)
    parser.add_argument('--exp_root', type=str, default=exp_root)
    parser.add_argument('--exact_log_dir', action='store_true', default=False,
                        help='log dir = <exp_root>/simgcd/log/<exp_name> (no timestamp, no | characters)')
    parser.add_argument('--transform', type=str, default='imagenet')
    parser.add_argument('--sup_weight', type=float, default=0.35)
    parser.add_argument('--n_views', default=2, type=int)

    parser.add_argument('--memax_weight', type=float, default=2)
    parser.add_argument('--warmup_teacher_temp', default=0.07, type=float)
    parser.add_argument('--teacher_temp', default=0.04, type=float)
    parser.add_argument('--warmup_teacher_temp_epochs', default=30, type=int)

    # momentum teacher
    parser.add_argument('--use_momentum_teacher', action='store_true', default=False)
    parser.add_argument('--teacher_m0', type=float, default=0.996)
    parser.add_argument('--teacher_fused', action='store_true', default=False, help='DEPRECATED, do not use')
    parser.add_argument('--teacher_warmup_epoch', type=int, default=0)

    parser.add_argument('--fp16', action='store_true', default=False)
    parser.add_argument('--print_freq', default=10, type=int)
    parser.add_argument('--no_tqdm', dest='tqdm', action='store_false', default=True)
    parser.add_argument('--exp_name', default=None, type=str)
    parser.add_argument('--resume', type=str, default=None, help='model.pt written by this trainer')
    parser.add_argument('--snapshot_epochs', type=str, default='',
                        help='comma list of epochs to keep a weights-only snapshot, e.g. "50,100"')

    # evaluation (F1/F2)
    parser.add_argument('--eval_primary', type=str, default='head', choices=list(EVAL_HEADS),
                        help='number used for summaries/oracle lines. head = argmax of the model output '
                             '(SimGCD protocol); same meaning with and without parts.')
    parser.add_argument('--eval_freq', type=int, default=1,
                        help='Run head/global eval every N epochs (+ last epoch & kmeans epochs). '
                             'Does not affect training trajectory; speeds up Kaggle runs significantly.')
    parser.add_argument('--save_freq', type=int, default=1,
                        help='Save resumable model.pt every N epochs (+ last epoch & time-budget stop).')
    parser.add_argument('--kmeans_eval_freq', type=int, default=10,
                        help='K-means heads every N epochs (+ last epoch). 0 = only in the final eval.')
    parser.add_argument('--final_kmeans_seeds', type=str, default='0,1,2,3,4')
    parser.add_argument('--save_best_ckpt', action='store_true', default=False,
                        help='also save the test-oracle checkpoint (diagnostics only)')

    # ProtoTail part branch
    parser.add_argument('--use_parts', action='store_true', default=False)
    parser.add_argument('--num_slots', type=int, default=3)
    parser.add_argument('--part_lambda', type=float, default=0.5)
    parser.add_argument('--tau_c', type=float, default=0.1)
    parser.add_argument('--aux_weight', type=float, default=0.5)
    parser.add_argument('--ablate_confidence', action='store_true', default=False)
    parser.add_argument('--aux_detach_global', action='store_true', default=False,
                        help='fused = global.detach() + lambda*g_part (cuts the dlogit channel)')
    parser.add_argument('--aux_detach_patches', action='store_true', default=False,
                        help='slots read detached patch tokens (cuts the dpatch channel)')
    parser.add_argument('--xce_weight', type=float, default=0.0,
                        help='dose control: extra labeled CE on the global head (use WITHOUT --use_parts)')
    parser.add_argument('--part_late_lr', type=float, default=0.0,
                        help='>0 re-adds block 11 to the part optimizer (legacy double-step). Keep 0.')
    parser.add_argument('--proto_ema_start', type=int, default=30)
    parser.add_argument('--novel_ema_end', type=int, default=60)
    # tail-aware capacity (F3)
    parser.add_argument('--ablate_adaptive_capacity', action='store_true', default=False,
                        help='turn OFF the tail-aware capacity loss (ProtoTail "w/o Tail")')
    parser.add_argument('--est_freq', type=int, default=10)
    parser.add_argument('--cap_weight', type=float, default=0.05)
    parser.add_argument('--est_kmeans_n_init', type=int, default=10)

    # pseudo labeling
    parser.add_argument('--enable_pseudo_labeling', action='store_true', default=False)
    parser.add_argument('--pseudo_mode', type=int, default=1, choices=[0, 1, 2, 3])
    parser.add_argument('--confidence_threshold', type=float, default=0.9)
    parser.add_argument('--pseudo_conf_bar', type=float, default=0.5)
    parser.add_argument('--pseudo_bar_k', type=float, default=2.0)
    parser.add_argument('--pseudo_min_hi', type=int, default=10)
    parser.add_argument('--pseudo_top_ratio', type=float, default=0.8)
    parser.add_argument('--max_samples_per_class', type=int, default=500)
    parser.add_argument('--pseudo_update_freq', type=int, default=10)
    parser.add_argument('--max_pseudo_iterations', type=int, default=20)
    parser.add_argument('--pseudo_warmup_epoch', type=int, default=30)
    parser.add_argument('--enable_novel_pseudo', action='store_true', default=False)
    parser.add_argument('--novel_warmup_epoch', type=int, default=50)
    parser.add_argument('--novel_update_freq', type=int, default=10)
    parser.add_argument('--max_novel_iterations', type=int, default=2)
    parser.add_argument('--novel_max_samples', type=int, default=100)
    parser.add_argument('--novel_jaccard_th', type=float, default=0.6)
    parser.add_argument('--novel_agree_th', type=float, default=0.7)
    parser.add_argument('--novel_min_size', type=int, default=10)

    # LP-FT (M1 / HW / LR02)
    parser.add_argument('--head_warmup_epochs', type=int, default=0,
                        help='LP-FT: initial epochs (0..W-1) with trainable backbone blocks frozen (requires_grad=False).')
    parser.add_argument('--bb_ramp_epochs', type=int, default=0,
                        help='LP-FT: linear ramp epochs for backbone LR after warmup (0 = immediate step to bb_lr_scale).')
    parser.add_argument('--bb_lr_scale', type=float, default=1.0,
                        help='LP-FT: post-ramp backbone LR scale factor in (0, 1].')

    # Pillar 2 v2 (EB-Ward / Cap-Ward): Projection-Space EB-FNM + D_U-only EB-Prior
    parser.add_argument('--enable_eb_v2', action='store_true', default=False,
                        help='Enable Pillar 2 v2 (D_U-only EB-Prior + Projection-Space EB-FNM).')
    parser.add_argument('--eb_no_prior', action='store_true', default=False,
                        help='Disable D_U-only EB-Prior (keep vanilla me_max) when --enable_eb_v2 is set.')
    parser.add_argument('--eb_no_fnm', action='store_true', default=False,
                        help='Disable projection-space EB-FNM when --enable_eb_v2 is set.')
    parser.add_argument('--eb_mode', type=str, default='cap_ward', choices=['cap_ward', 'eb_ward', 'ward'])
    parser.add_argument('--eb_kappa', type=float, default=1.5)
    parser.add_argument('--eb_overcluster_ratio', type=int, default=2)
    parser.add_argument('--eb_prior_power', type=float, default=0.75)
    parser.add_argument('--eb_refresh_freq', type=int, default=10)
    parser.add_argument('--eb_fnm_start', type=int, default=5)
    parser.add_argument('--eb_final_eval', action='store_true', default=False,
                        help='Also run final Pillar 1 (CapWard/EBWard/Ward + 10-NN) eval even if --enable_eb_v2 is off.')
    return parser


def validate_args(args, parser):
    if int(args.early_stop_patience or 0) > 0:
        parser.error('--early_stop_patience was early stopping on the TEST set and is removed '
                     '(simgcd-fix-v1). Report the last epoch; use --max_hours/--resume for time limits.')
    if args.teacher_fused:
        parser.error('--teacher_fused is broken (frozen random prototypes in the teacher). Remove it.')
    if args.eval_primary == 'km_concat' and not args.use_parts:
        parser.error('--eval_primary km_concat needs --use_parts (use km_cls for every row instead).')
    if args.xce_weight > 0 and args.use_parts:
        parser.error('--xce_weight is the no-parts dose control; do not combine it with --use_parts.')
    if (args.aux_detach_global or args.aux_detach_patches) and not args.use_parts:
        parser.error('--aux_detach_* only make sense with --use_parts.')
    for f in args.eval_funcs:
        if f not in ('v2', 'v2b'):
            parser.error(f'--eval_funcs {f!r} unknown (use v2 or v2b)')
    w = int(getattr(args, 'head_warmup_epochs', 0) or 0)
    r = int(getattr(args, 'bb_ramp_epochs', 0) or 0)
    s = float(getattr(args, 'bb_lr_scale', 1.0))
    if w < 0:
        parser.error(f'--head_warmup_epochs must be >= 0 (got {w})')
    if r < 0:
        parser.error(f'--bb_ramp_epochs must be >= 0 (got {r})')
    if s <= 0.0 or s > 1.0:
        parser.error(f'--bb_lr_scale must be in (0, 1] (got {s})')
    if lpft_active(args):
        if w + r >= int(args.epochs):
            parser.error(f'LP-FT requires head_warmup_epochs + bb_ramp_epochs < epochs '
                         f'(got {w} + {r} >= {args.epochs})')
        if float(args.part_late_lr) > 0:
            parser.error('LP-FT cannot be combined with --part_late_lr > 0 (block 11 would be stepped by two optimizers).')
        if int(args.grad_from_block) >= 12:
            parser.error(f'LP-FT requires at least one trainable backbone block (got --grad_from_block {args.grad_from_block}).')


def _git_commit():
    try:
        return subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True,
                              cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip() or 'n/a'
    except Exception:
        return 'n/a'


def build_model(args):
    from backbone_adapter import load_backbone, backbone_spec, set_finetune_blocks
    backbone = load_backbone(args.backbone)
    if args.warmup_model_dir is not None:
        args.logger.info(f'Loading weights from {args.warmup_model_dir}')
        backbone.load_state_dict(torch.load(args.warmup_model_dir, map_location='cpu'))
    spec = backbone_spec(args.backbone)
    args.image_size = spec['image_size']
    args.feat_dim = spec['feat_dim']
    args.patch_size = spec['patch_size']
    args.num_mlp_layers = 3
    args.mlp_out_dim = args.num_labeled_classes + args.num_unlabeled_classes
    set_finetune_blocks(backbone, args.grad_from_block)
    projector = DINOHead(in_dim=args.feat_dim, out_dim=args.mlp_out_dim, nlayers=args.num_mlp_layers)
    return wrap_model(backbone, projector, args)


def wrap_model(backbone, projector, args):
    if args.use_parts:
        from part_modules import LatentPartModule, PartPrototypeBank, PartFusedModel
        part_module = LatentPartModule(dim=args.feat_dim, num_slots=args.num_slots)
        part_bank = PartPrototypeBank(num_classes=args.num_classes, num_slots=args.num_slots, dim=args.feat_dim)
        nn.init.constant_(part_bank.gate_logits, float(args.gate_init))
        model = PartFusedModel(backbone, projector, part_module, part_bank, part_lambda=args.part_lambda,
                               detach_global=args.aux_detach_global,
                               detach_patches=args.aux_detach_patches).to(DEVICE)
        args.logger.info(f'[AdaPart] Enabled: M={args.num_slots} slots, C={args.num_classes}, d={args.feat_dim}, '
                         f'gate_init={args.gate_init}, aux_weight={args.aux_weight}, '
                         f'detach_global={args.aux_detach_global}, detach_patches={args.aux_detach_patches}, '
                         f'tail-aware={"OFF" if args.ablate_adaptive_capacity else "ON"}')
        return model
    return nn.Sequential(backbone, projector).to(DEVICE)


def build_loaders(args, train_transform, test_transform):
    train_dataset, test_dataset, unlabelled_train_examples_test, datasets = get_datasets(
        args.dataset_name, train_transform, test_transform, args)

    # Test-transform copies used by pseudo-labeling and dist_est (F3/F7).
    labelled_test = deepcopy(datasets['train_labelled'])
    labelled_test.transform = test_transform
    train_all_test = MergedDataset(labelled_dataset=deepcopy(labelled_test),
                                   unlabelled_dataset=deepcopy(unlabelled_train_examples_test))

    label_len = len(train_dataset.labelled_dataset)
    unlabelled_len = len(train_dataset.unlabelled_dataset)
    sample_weights = [1 if i < label_len else label_len / unlabelled_len for i in range(len(train_dataset))]
    sampler = torch.utils.data.WeightedRandomSampler(torch.DoubleTensor(sample_weights),
                                                     num_samples=len(train_dataset))
    pin = DEVICE.type == 'cuda'
    train_loader = DataLoader(train_dataset, num_workers=args.num_workers, batch_size=args.batch_size,
                              shuffle=False, sampler=sampler, drop_last=True, pin_memory=pin)
    test_loader_unlabelled = DataLoader(unlabelled_train_examples_test, num_workers=args.num_workers,
                                        batch_size=256, shuffle=False, pin_memory=False)
    test_loader_labelled = DataLoader(test_dataset, num_workers=args.num_workers,
                                      batch_size=256, shuffle=False, pin_memory=False)
    args._lab_test_loader = DataLoader(labelled_test, num_workers=args.num_workers, batch_size=256,
                                       shuffle=False, pin_memory=False)
    args._train_all_test_loader = DataLoader(train_all_test, num_workers=args.num_workers, batch_size=256,
                                             shuffle=False, pin_memory=False)
    args.logger.info(f'[DATA] {args.dataset_name} imb_ratio={args.imb_ratio} | labelled={label_len} '
                     f'unlabelled={unlabelled_len} test={len(test_dataset)} | known={args.num_labeled_classes} '
                     f'novel={args.num_unlabeled_classes}')
    return train_loader, test_loader_labelled, test_loader_unlabelled


def load_resume(model, args):
    args.start_epoch = 0
    args._resume_state = {}
    if not args.resume:
        return
    if not os.path.isfile(args.resume):
        raise FileNotFoundError(f'--resume not found: {args.resume}')
    ckpt = torch.load(args.resume, map_location='cpu', weights_only=False)
    state = ckpt.get('model', ckpt) if isinstance(ckpt, dict) else ckpt
    missing, unexpected = model.load_state_dict(state, strict=False)
    args.logger.info(f'[RESUME] {args.resume}: missing={len(missing)} unexpected={len(unexpected)} '
                     f'fix_version={ckpt.get("fix_version", "pre-fix") if isinstance(ckpt, dict) else "?"}')
    if isinstance(ckpt, dict):
        args.start_epoch = int(ckpt.get('epoch', 0) or 0)
        args._resume_state = {k: ckpt.get(k) for k in
                              ('optimizer', 'optimizer_part', 'optimizer_gate',
                               'teacher', 'pseudo_state', 'bb_init')}
    args.logger.info(f'[RESUME] start_epoch={args.start_epoch}')


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(args, parser)
    args = get_class_splits(args)
    args.num_labeled_classes = len(args.train_classes)
    args.num_unlabeled_classes = len(args.unlabeled_classes)
    args.num_classes = args.num_labeled_classes + args.num_unlabeled_classes

    init_experiment(args, runner_name=['simgcd'], exp_id=(args.exp_name if args.exact_log_dir else None))
    args.logger.info(f'[{FIX_VERSION}] m1={M1_VERSION} commit={_git_commit()} device={DEVICE} torch={torch.__version__}')
    args.logger.info(f'Using evaluation function {args.eval_funcs[0]} to print results')
    if DEVICE.type == 'cuda':
        torch.backends.cudnn.benchmark = True

    args.interpolation = 3
    args.crop_pct = 0.875

    # seed BEFORE model init so init/sampler/aug are reproducible
    if args.seed is not None and args.seed >= 0:
        import random as _random
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        np.random.seed(args.seed)
        _random.seed(args.seed)
        args.logger.info(f'[SEED] explicit train_seed={args.seed}')
    else:
        args.logger.info('[SEED] legacy unseeded run (not reproducible; use --seed for paper repeats)')
    args.train_seed = args.seed

    model = build_model(args)
    args.logger.info(f'model build: backbone={args.backbone} (feat_dim={args.feat_dim}, patch={args.patch_size})')

    train_transform, test_transform = get_transform(args.transform, image_size=args.image_size, args=args)
    train_transform = ContrastiveLearningViewGenerator(base_transform=train_transform, n_views=args.n_views)
    train_loader, test_loader_labelled, test_loader_unlabelled = build_loaders(args, train_transform, test_transform)

    args._snapshot_epochs = {int(x) for x in str(args.snapshot_epochs).split(',') if x.strip()}
    load_resume(model, args)

    eff = {k: v for k, v in vars(args).items()
           if not k.startswith('_') and isinstance(v, (int, float, str, bool, list, type(None)))}
    eff['m1_version'] = M1_VERSION
    eff['train_classes'] = [int(c) for c in args.train_classes]
    eff['unlabeled_classes'] = [int(c) for c in args.unlabeled_classes]
    with open(os.path.join(args.log_dir, 'effective_config.json'), 'w', encoding='utf-8') as f:
        json.dump(eff, f, indent=2, default=str)
    args.logger.info('[CONFIG] ' + json.dumps({k: eff[k] for k in sorted(eff) if k not in
                                               ('train_classes', 'unlabeled_classes')}, default=str))

    train(model, train_loader, test_loader_labelled, test_loader_unlabelled, args)


if __name__ == '__main__':
    main()
