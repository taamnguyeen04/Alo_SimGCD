import torch
import torch.distributed as dist
import numpy as np
from scipy.optimize import linear_sum_assignment as linear_assignment

MMF_KEYS = ('known_many', 'known_med', 'known_few', 'novel_many', 'novel_med', 'novel_few')


def set_args_mmf(args, train_loader):
    """Ported from BaCon (alogcd_fglt/util/cluster_and_log_utils.py).

    Splits known and novel classes into Many / Med / Few using per-class image
    counts over D_L U D_U in the evaluation label space (via
    pseudo.build_uq_to_true_label). Thresholds sit at indices int(1/3 * N) and
    int(2/3 * N) of descending counts, with '>' for Many and '<' for Few
    (and the CIFAR-10 special case when len(k_cls_idx) == 5).
    """
    from pseudo import build_uq_to_true_label, _dataset_targets

    ds = train_loader.dataset
    if hasattr(ds, 'labelled_dataset') and hasattr(ds, 'unlabelled_dataset'):
        lab_map = build_uq_to_true_label(ds.labelled_dataset)
        unl_map = build_uq_to_true_label(ds.unlabelled_dataset)
        labelled_targets = list(lab_map.values()) if lab_map else (_dataset_targets(ds.labelled_dataset) or [])
        unlabelled_targets = list(unl_map.values()) if unl_map else (_dataset_targets(ds.unlabelled_dataset) or [])
        train_loader_targets = labelled_targets + unlabelled_targets
    else:
        tmap = build_uq_to_true_label(ds)
        train_loader_targets = list(tmap.values()) if tmap else (_dataset_targets(ds) or [])

    if not train_loader_targets:
        raise ValueError('set_args_mmf: could not extract training targets from train_loader.dataset')

    train_loader_targets = torch.tensor(train_loader_targets, dtype=torch.long)
    known_train_loader_targets = train_loader_targets[train_loader_targets < args.num_labeled_classes]
    unknown_train_loader_targets = train_loader_targets[train_loader_targets >= args.num_labeled_classes]

    k_cls_idx, ins_num = torch.unique(known_train_loader_targets, return_counts=True)
    val, idx = torch.sort(ins_num, descending=True)

    if len(k_cls_idx) == 5:  # CIFAR-10
        many_thre = val[1]
        few_thre = val[2]
    else:
        many_thre = val[int(1 / 3 * len(k_cls_idx))]
        few_thre = val[int(2 / 3 * len(k_cls_idx))]

    known_many_cls = k_cls_idx[ins_num > many_thre]
    known_few_cls = k_cls_idx[ins_num < few_thre]
    known_median_cls = k_cls_idx[(ins_num <= many_thre) & (ins_num >= few_thre)]
    assert len(k_cls_idx) == (len(known_many_cls) + len(known_few_cls) + len(known_median_cls))

    uk_cls_idx, ins_num = torch.unique(unknown_train_loader_targets, return_counts=True)
    val, idx = torch.sort(ins_num, descending=True)

    if len(k_cls_idx) == 5:  # CIFAR-10
        many_thre = val[1]
        few_thre = val[2]
    else:
        many_thre = val[int(1 / 3 * len(uk_cls_idx))]
        few_thre = val[int(2 / 3 * len(uk_cls_idx))]

    unknown_many_cls = uk_cls_idx[ins_num > many_thre]
    unknown_few_cls = uk_cls_idx[ins_num < few_thre]
    unknown_median_cls = uk_cls_idx[(ins_num <= many_thre) & (ins_num >= few_thre)]
    assert len(uk_cls_idx) == (len(unknown_many_cls) + len(unknown_few_cls) + len(unknown_median_cls))

    # Strict invariants: known group < num_labeled_classes, disjoint partition covering every class
    assert all(int(c) < args.num_labeled_classes for c in k_cls_idx.tolist())
    assert all(int(c) >= args.num_labeled_classes for c in uk_cls_idx.tolist())
    group_sets = [
        set(known_many_cls.tolist()), set(known_median_cls.tolist()), set(known_few_cls.tolist()),
        set(unknown_many_cls.tolist()), set(unknown_median_cls.tolist()), set(unknown_few_cls.tolist()),
    ]
    assert sum(len(g) for g in group_sets) == len(set().union(*group_sets)) == len(k_cls_idx) + len(uk_cls_idx)

    args.known_many_cls = known_many_cls
    args.known_median_cls = known_median_cls
    args.known_few_cls = known_few_cls
    args.unknown_many_cls = unknown_many_cls
    args.unknown_median_cls = unknown_median_cls
    args.unknown_few_cls = unknown_few_cls
    args.k_cls_idx = k_cls_idx

    msg = (f'[MMF] Known Many={len(known_many_cls)} Med={len(known_median_cls)} Few={len(known_few_cls)} | '
           f'Novel Many={len(unknown_many_cls)} Med={len(unknown_median_cls)} Few={len(unknown_few_cls)}')
    if getattr(args, 'logger', None) is not None:
        args.logger.info(msg)
    else:
        print(msg)


def calculate_acc(ind_map, w, list_targets):
    """Ported verbatim from BaCon (alogcd_fglt/util/cluster_and_log_utils.py).

    Returns per-group accuracy in [0, 100], or -1.0 when targets is None or empty.
    """
    acc_list = []
    for targets in list_targets:
        if targets is None:
            acc_list.append(-1.)
            continue
        targets = targets.numpy().tolist() if hasattr(targets, 'numpy') else list(targets)
        acc = 0
        total_instances = 0

        for i in targets:
            if i in ind_map and i < w.shape[1]:
                acc += w[ind_map[i], i]
                total_instances += sum(w[:, i])

        if total_instances != 0:
            acc /= total_instances
            acc_list.append(acc * 100)
        else:
            acc_list.append(-1.)

    return acc_list


def compute_mmf_from_assignment(ind_map, w, args):
    """Compute the 6 Many/Med/Few accuracies in [0, 1] (None if group empty)
    from split_cluster_acc_v2's exact Hungarian alignment (ind_map, w)."""
    if args is None or not hasattr(args, 'known_many_cls'):
        return None
    list_targets = [
        args.known_many_cls, args.known_median_cls, args.known_few_cls,
        args.unknown_many_cls, args.unknown_median_cls, args.unknown_few_cls,
    ]
    acc_pct = calculate_acc(ind_map=ind_map, w=w, list_targets=list_targets)
    return {k: (float(v) / 100.0 if v >= 0.0 else None) for k, v in zip(MMF_KEYS, acc_pct)}


def compute_nmi_ari(y_true, y_pred):
    """Label-free clustering quality (permutation-invariant, no Hungarian).

    Returns (nmi, ari) floats, or (None, None) if sklearn is unavailable.
    Ported from BaCon (generality track) for SOTA-comparable reporting.
    """
    try:
        from sklearn.metrics import (adjusted_rand_score,
                                     normalized_mutual_info_score)
    except Exception:
        return None, None
    try:
        y_true = np.asarray(y_true, dtype=int)
        y_pred = np.asarray(y_pred, dtype=int)
        return (float(normalized_mutual_info_score(
                    y_true, y_pred, average_method='arithmetic')),
                float(adjusted_rand_score(y_true, y_pred)))
    except Exception:
        return None, None


def all_sum_item(item):
    item = torch.tensor(item).cuda()
    dist.all_reduce(item)
    return item.item()

def split_cluster_acc_v2(y_true, y_pred, mask, return_assignment=False):
    """
    Calculate clustering accuracy. Require scikit-learn installed
    First compute linear assignment on all data, then look at how good the accuracy is on subsets

    # Arguments
        mask: Which instances come from old classes (True) and which ones come from new classes (False)
        y: true labels, numpy.array with shape `(n_samples,)`
        y_pred: predicted labels, numpy.array with shape `(n_samples,)`

    # Return
        accuracy, in [0,1] (and ind_map, w if return_assignment=True)
    """
    y_true = y_true.astype(int)

    old_classes_gt = set(y_true[mask])
    new_classes_gt = set(y_true[~mask])

    assert y_pred.size == y_true.size
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=int)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1

    ind = linear_assignment(w.max() - w)
    ind = np.vstack(ind).T

    ind_map = {j: i for i, j in ind}
    total_acc = sum([w[i, j] for i, j in ind])
    total_instances = y_pred.size
    try: 
        if dist.get_world_size() > 0:
            total_acc = all_sum_item(total_acc)
            total_instances = all_sum_item(total_instances)
    except:
        pass
    total_acc /= total_instances

    old_acc = 0
    total_old_instances = 0
    for i in old_classes_gt:
        old_acc += w[ind_map[i], i]
        total_old_instances += sum(w[:, i])
    
    try:
        if dist.get_world_size() > 0:
            old_acc = all_sum_item(old_acc)
            total_old_instances = all_sum_item(total_old_instances)
    except:
        pass
    old_acc /= total_old_instances

    new_acc = 0
    total_new_instances = 0
    for i in new_classes_gt:
        new_acc += w[ind_map[i], i]
        total_new_instances += sum(w[:, i])
    
    try:
        if dist.get_world_size() > 0:
            new_acc = all_sum_item(new_acc)
            total_new_instances = all_sum_item(total_new_instances)
    except:
        pass
    new_acc /= total_new_instances

    if return_assignment:
        return total_acc, old_acc, new_acc, ind_map, w
    return total_acc, old_acc, new_acc


def split_cluster_acc_v2_balanced(y_true, y_pred, mask, return_assignment=False):
    """
    Calculate clustering accuracy. Require scikit-learn installed
    First compute linear assignment on all data, then look at how good the accuracy is on subsets

    # Arguments
        mask: Which instances come from old classes (True) and which ones come from new classes (False)
        y: true labels, numpy.array with shape `(n_samples,)`
        y_pred: predicted labels, numpy.array with shape `(n_samples,)`

    # Return
        accuracy, in [0,1]
    """
    y_true = y_true.astype(int)

    old_classes_gt = set(y_true[mask])
    new_classes_gt = set(y_true[~mask])

    assert y_pred.size == y_true.size
    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=int)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1

    ind = linear_assignment(w.max() - w)
    ind = np.vstack(ind).T

    ind_map = {j: i for i, j in ind}

    old_acc = np.zeros(len(old_classes_gt))
    total_old_instances = np.zeros(len(old_classes_gt))
    for idx, i in enumerate(old_classes_gt):
        old_acc[idx] += w[ind_map[i], i]
        total_old_instances[idx] += sum(w[:, i])

    new_acc = np.zeros(len(new_classes_gt))
    total_new_instances = np.zeros(len(new_classes_gt))
    for idx, i in enumerate(new_classes_gt):
        new_acc[idx] += w[ind_map[i], i]
        total_new_instances[idx] += sum(w[:, i])

    try:
        if dist.get_world_size() > 0:
            old_acc, new_acc = torch.from_numpy(old_acc).cuda(), torch.from_numpy(new_acc).cuda()
            dist.all_reduce(old_acc), dist.all_reduce(new_acc)
            dist.all_reduce(total_old_instances), dist.all_reduce(total_new_instances)
            old_acc, new_acc = old_acc.cpu().numpy(), new_acc.cpu().numpy()
            total_old_instances, total_new_instances = total_old_instances.cpu().numpy(), total_new_instances.cpu().numpy()
    except:
        pass

    total_acc = np.concatenate([old_acc, new_acc]) / np.concatenate([total_old_instances, total_new_instances])
    old_acc /= total_old_instances
    new_acc /= total_new_instances
    total_acc, old_acc, new_acc = total_acc.mean(), old_acc.mean(), new_acc.mean()
    if return_assignment:
        return total_acc, old_acc, new_acc, ind_map, w
    return total_acc, old_acc, new_acc


EVAL_FUNCS = {
    'v2': split_cluster_acc_v2,
    'v2b': split_cluster_acc_v2_balanced
}

def log_accs_from_preds(y_true, y_pred, mask, eval_funcs, save_name, T=None,
                        print_output=True, args=None, return_mmf=False):

    """
    Given a list of evaluation functions to use (e.g ['v1', 'v2']) evaluate and log ACC results

    :param y_true: GT labels
    :param y_pred: Predicted indices
    :param mask: Which instances belong to Old and New classes
    :param T: Epoch
    :param eval_funcs: Which evaluation functions to use
    :param save_name: What are we evaluating ACC on
    :param writer: Tensorboard logger
    :return:
    """

    mask = mask.astype(bool)
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)

    # Clustering structure (no Hungarian needed) — logged once per call.
    nmi, ari = compute_nmi_ari(y_true, y_pred)
    mmf = None

    for i, f_name in enumerate(eval_funcs):

        acc_f = EVAL_FUNCS[f_name]
        all_acc, old_acc, new_acc, ind_map, w = acc_f(y_true, y_pred, mask, return_assignment=True)
        log_name = f'{save_name}_{f_name}'

        if i == 0:
            to_return = (all_acc, old_acc, new_acc, nmi, ari)
            if return_mmf:
                mmf = compute_mmf_from_assignment(ind_map, w, args)

        if print_output:
            print_str = f'Epoch {T}, {log_name}: All {all_acc:.4f} | Old {old_acc:.4f} | New {new_acc:.4f}'
            nmi_str = f'{nmi:.4f}' if nmi is not None else 'n/a'
            ari_str = f'{ari:.4f}' if ari is not None else 'n/a'
            # NOTE (generality track): original code swallowed ALL detail lines on
            # single-GPU runs because dist.get_rank() raises without init_process_group.
            # Fixed: single-process always logs; multi-GPU keeps rank-0 gating.
            try:
                should_log = (dist.get_rank() == 0)
            except Exception:
                should_log = True
            if should_log:
                try:
                    args.logger.info(print_str)
                    args.logger.info(f'Clustering structure: NMI {nmi_str} | ARI {ari_str}')
                except Exception:
                    print(print_str)
                    print(f'Clustering structure: NMI {nmi_str} | ARI {ari_str}')

    if return_mmf:
        return to_return, mmf
    return to_return