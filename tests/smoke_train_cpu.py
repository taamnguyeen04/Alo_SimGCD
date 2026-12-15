"""End-to-end CPU smoke test of train.py (simgcd-fix-v1).

Runs the REAL train.main() on a tiny 12-block ViT + synthetic long-tailed data
for every launch configuration, then checks logs and final_metrics.json.
No GPU, no DINOv2, no dataset needed (~1-3 min on 2 CPU cores).

    python tests/smoke_train_cpu.py            # all configs
    SMOKE_ONLY=Full python tests/smoke_train_cpu.py
"""
import json
import os
import shutil
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'tests'))
os.chdir(REPO)

import torch  # noqa: E402

torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

import train as T  # noqa: E402
from _tiny import install_fakes  # noqa: E402

install_fakes(T)

COMMON = ['--dataset_name', 'fake', '--batch_size', '16', '--num_workers', '0', '--epochs', '6',
          '--lr', '0.05', '--print_freq', '1000', '--no_tqdm', '--seed', '0', '--exact_log_dir',
          '--kmeans_eval_freq', '2', '--final_kmeans_seeds', '0,1',
          '--warmup_teacher_temp_epochs', '2', '--memax_weight', '2']
SHORT = ['--proto_ema_start', '1', '--novel_ema_end', '2', '--est_freq', '2', '--est_kmeans_n_init', '2']
PSEUDO = ['--enable_pseudo_labeling', '--pseudo_mode', '1', '--pseudo_warmup_epoch', '2',
          '--pseudo_update_freq', '2', '--enable_novel_pseudo', '--novel_warmup_epoch', '2',
          '--novel_update_freq', '2', '--max_novel_iterations', '2', '--novel_min_size', '2',
          '--novel_jaccard_th', '0.0', '--novel_agree_th', '0.0']

CONFIGS = {
    'Base': [],
    'XCE': ['--xce_weight', '0.5'],
    'Prototype': ['--use_parts', '--ablate_adaptive_capacity'] + SHORT,
    'Prototype_Tailaware': ['--use_parts'] + SHORT,
    'Full_wo_Tail': ['--use_parts', '--ablate_adaptive_capacity'] + SHORT + PSEUDO,
    'Full': ['--use_parts', '--use_momentum_teacher'] + SHORT + PSEUDO,
    'Full_detach': ['--use_parts', '--aux_detach_global', '--aux_detach_patches'] + SHORT + PSEUDO
                   + ['--pseudo_mode', '2', '--confidence_threshold', '0.0'],
    'Base_pseudo_m3': PSEUDO + ['--pseudo_mode', '3', '--pseudo_bar_k', '0.0', '--pseudo_conf_bar', '0.0',
                                '--pseudo_min_hi', '1'],
    'HW': ['--head_warmup_epochs', '2', '--bb_ramp_epochs', '2', '--bb_lr_scale', '1.0'],
    'M1': ['--head_warmup_epochs', '2', '--bb_ramp_epochs', '2', '--bb_lr_scale', '0.2'],
    'LR02': ['--head_warmup_epochs', '0', '--bb_ramp_epochs', '0', '--bb_lr_scale', '0.2'],
    'M1_Prototype': ['--use_parts', '--ablate_adaptive_capacity',
                     '--head_warmup_epochs', '2', '--bb_ramp_epochs', '2', '--bb_lr_scale', '0.2'] + SHORT,
}

EXPECT_IN_LOG = {
    'Base': ['[simgcd-fix-v1]', '[LPFT] OFF', '[DRIFT]', '[EVAL ep0]', '[FINAL — REPORT] test', '[TEACHER] OFF'],
    'XCE': ['xce='],
    'Prototype': ['[TAIL-AWARE] OFF', '[AdaPart] gates', 'block-11 extra group: OFF', 'km_concat'],
    'Prototype_Tailaware': ['[TAIL-AWARE] estimate at start', '[TAIL-AWARE] after ep1', 'cap=',
                            'corr(gate_sum, M_target)'],
    'Full_wo_Tail': ['[PSEUDO LABELING] Iteration 1', '[NOVEL-PSEUDO] Iteration 1', '[D1 known door]'],
    'Full': ['[TEACHER] Momentum teacher ON', '[PSEUDO LABELING] Iteration 2'],
    'Full_detach': ['detach_global=True', 'detach_patches=True', '[MODE 2]'],
    'Base_pseudo_m3': ['[MODE 3]'],
    'HW': ['[LPFT] ON', 'phase=frozen', 'phase=ramp', 'phase=full', '[DRIFT]'],
    'M1': ['[LPFT] ON', 'phase=frozen', 'phase=ramp', 'phase=full', '[DRIFT]'],
    'LR02': ['[LPFT] ON', 'recipe=LR02', 'phase=full', '[DRIFT]'],
    'M1_Prototype': ['[LPFT] ON', 'phase=frozen', 'phase=ramp', 'phase=full', '[DRIFT]',
                     '[AdaPart] gates', 'km_concat'],
}


class EmaCounter:
    """Counts prototype EMA calls per epoch to check F5 (known unbounded, novel <= end)."""

    def __init__(self):
        from part_modules import PartPrototypeBank
        self.cls = PartPrototypeBank
        self.orig_known, self.orig_novel = PartPrototypeBank.update_ema, PartPrototypeBank.update_ema_novel
        self.known, self.novel = 0, 0

    def __enter__(self):
        me = self

        def k(self_, *a, **kw):
            me.known += 1
            return me.orig_known(self_, *a, **kw)

        def n(self_, *a, **kw):
            me.novel += 1
            return me.orig_novel(self_, *a, **kw)
        self.cls.update_ema, self.cls.update_ema_novel = k, n
        return self

    def __exit__(self, *exc):
        self.cls.update_ema, self.cls.update_ema_novel = self.orig_known, self.orig_novel


def read_log(log_dir):
    with open(os.path.join(log_dir, 'log.txt'), encoding='utf-8') as f:
        return f.read()


def run(name, extra, root):
    argv = COMMON + ['--exp_root', root, '--exp_name', name] + extra
    t0 = time.time()
    with EmaCounter() as ema:
        T.main(argv)
    log_dir = os.path.join(root, 'simgcd', 'log', name)
    return log_dir, ema, time.time() - t0


def main():
    only = os.environ.get('SMOKE_ONLY')
    root = tempfile.mkdtemp(prefix='simgcd_smoke_')
    problems = []
    try:
        for name, extra in CONFIGS.items():
            if only and name != only:
                continue
            try:
                log_dir, ema, dt = run(name, extra, root)
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                problems.append(f'{name}: CRASH {e!r}')
                continue
            log = read_log(log_dir)
            fm_path = os.path.join(log_dir, 'final_metrics.json')
            if not os.path.isfile(fm_path):
                problems.append(f'{name}: final_metrics.json missing')
            else:
                fm = json.load(open(fm_path))
                heads = set(fm['splits']['test'])
                need = {'head', 'global', 'km_cls'} | ({'km_concat'} if '--use_parts' in extra else set())
                if not need <= heads:
                    problems.append(f'{name}: final heads {heads} missing {need - heads}')
                if 'all_std' not in fm['splits']['test']['km_cls']:
                    problems.append(f'{name}: no multi-seed std in final km_cls')
            for needle in EXPECT_IN_LOG.get(name, []):
                if needle not in log:
                    problems.append(f'{name}: log lacks {needle!r}')
            if 'ORACLE-BEST' in log and 'DO NOT REPORT' not in log:
                problems.append(f'{name}: oracle line without warning')
            if '--use_parts' in extra:
                # epochs 0..5, ema_start=1 -> known EMA on epochs 1..5, novel on 1..2
                if ema.known == 0 or ema.novel == 0:
                    problems.append(f'{name}: EMA never ran (known={ema.known}, novel={ema.novel})')
                elif not ema.known > ema.novel * 1.8:
                    problems.append(f'{name}: known EMA seems bounded like novel '
                                    f'(known={ema.known}, novel={ema.novel})')
            print(f'[SMOKE] {name:20s} ok in {dt:5.1f}s  (EMA calls known={ema.known} novel={ema.novel})',
                  flush=True)

        # resume: continue Full from its model.pt for 2 more epochs (pseudo state must come back)
        if not only or only == 'Full':
            src = os.path.join(root, 'simgcd', 'log', 'Full', 'checkpoints', 'model.pt')
            if os.path.isfile(src):
                ck = torch.load(src, map_location='cpu', weights_only=False)
                n_ps = len(ck.get('pseudo_state', {}).get('samples', []))
                argv_extra = CONFIGS['Full'] + ['--resume', src, '--epochs', '8']
                log_dir, _, dt = run('Full_resume', argv_extra, root)
                log = read_log(log_dir)
                for needle in ('[RESUME] start_epoch=6', '[RESUME] teacher state restored',
                               f'[RESUME] pseudo state restored: {n_ps} samples', '[FINAL — REPORT] test'):
                    if needle not in log:
                        problems.append(f'Full_resume: log lacks {needle!r}')
                print(f'[SMOKE] {"Full_resume":20s} ok in {dt:5.1f}s  ({n_ps} pseudo samples carried over)')

        # resume M1 starting in the middle of the frozen warmup phase (after ep0 -> ep1..ep5)
        if not only or only == 'M1':
            m1_p1_dir, _, _ = run('M1_part1', CONFIGS['M1'] + ['--max_hours', '1e-9'], root)
            src_m1 = os.path.join(m1_p1_dir, 'checkpoints', 'model.pt')
            if os.path.isfile(src_m1):
                log_dir, _, dt = run('M1_resume', CONFIGS['M1'] + ['--resume', src_m1], root)
                log = read_log(log_dir)
                for needle in ('[RESUME] start_epoch=1', '[RESUME] bb_init restored',
                               '[LPFT] ep1 phase=frozen', '[LPFT] ep2 phase=ramp',
                               '[LPFT] ep3 phase=full', '[DRIFT] ep1 bb_rel_drift=0.000000',
                               '[FINAL — REPORT] test'):
                    if needle not in log:
                        problems.append(f'M1_resume: log lacks {needle!r}')
                print(f'[SMOKE] {"M1_resume":20s} ok in {dt:5.1f}s  (resumed mid-warmup)')
    finally:
        if os.environ.get('SMOKE_KEEP'):
            print('[SMOKE] kept outputs in', root)
        else:
            shutil.rmtree(root, ignore_errors=True)

    if problems:
        print('\nPROBLEMS:')
        for p in problems:
            print(' -', p)
        sys.exit(1)
    print('\nALL SMOKE CONFIGS PASSED')


if __name__ == '__main__':
    main()
