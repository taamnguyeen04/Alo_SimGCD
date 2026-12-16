import os
import random
from copy import deepcopy

import numpy as np
import torch
import torchvision

from config import imagenet_root
from data.LT_dataset import LT_Dataset
from data.data_utils import subsample_instances

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class ImageNetBase(torchvision.datasets.ImageFolder):

    def __init__(self, root, transform):

        super(ImageNetBase, self).__init__(root, transform)

        self.uq_idxs = np.array(range(len(self)))

    def __getitem__(self, item):

        img, label = super().__getitem__(item)
        uq_idx = self.uq_idxs[item]

        return img, label, uq_idx


def subsample_dataset(dataset, idxs):

    imgs_ = []
    for i in idxs:
        imgs_.append(dataset.imgs[i])
    dataset.imgs = imgs_

    samples_ = []
    for i in idxs:
        samples_.append(dataset.samples[i])
    dataset.samples = samples_

    dataset.targets = np.array(dataset.targets)[idxs].tolist()
    dataset.uq_idxs = dataset.uq_idxs[idxs]

    return dataset


def subsample_classes(dataset, include_classes=list(range(1000))):

    cls_idxs = [x for x, t in enumerate(dataset.targets) if t in include_classes]

    target_xform_dict = {}
    for i, k in enumerate(include_classes):
        target_xform_dict[k] = i

    dataset = subsample_dataset(dataset, cls_idxs)
    dataset.target_transform = lambda x: target_xform_dict[x]

    return dataset


def _subsample_lt_dataset(dataset, idxs):
    """BaCon-parity subsample for LT_Dataset (preserves img_path, targets, uq_idxs)."""
    dataset.img_path = [dataset.img_path[i] for i in idxs]
    dataset.targets = np.asarray(dataset.targets)[idxs].tolist()
    dataset.uq_idxs = dataset.uq_idxs[idxs]
    return dataset


def _subsample_lt_classes(dataset, include_classes):
    include_set = set(include_classes)
    cls_idxs = [x for x, t in enumerate(dataset.targets) if t in include_set]
    return _subsample_lt_dataset(dataset, cls_idxs)


def _concat_lt_datasets(parts):
    """Merge LT_Dataset parts into a single LT_Dataset in exact order.

    Matches torch.utils.data.ConcatDataset([p0, p1]) sample-for-sample while
    keeping .transform and .target_transform directly assignable (required by
    SimGCD's get_datasets / pseudo / MMF evaluation helpers).
    """
    merged = LT_Dataset(
        root=parts[0].root,
        txt=None,
        transform=parts[0].transform,
        target_transform=parts[0].target_transform,
    )
    merged.img_path = [p for ds in parts for p in ds.img_path]
    merged.targets = [int(t) for ds in parts for t in ds.targets]
    merged.uq_idxs = np.concatenate([ds.uq_idxs for ds in parts])
    return merged


def resolve_imagenet100_split_txts(root):
    """Locate BaCon ImageNet-100 LT train/test .txt files matching BaCon v5 exactly
    (supports standard ILSVRC .JPEG padded/unpadded, CMC _000000.jpg, and renamed layouts)."""
    from data.LT_dataset import resolve_in_synset_dir

    search_dirs = [
        os.path.join(_REPO_ROOT, 'splits', 'imagenet100'),
        os.path.join('splits', 'imagenet100'),
    ]
    env_splits = os.environ.get('SIMGCD_IMAGENET_SPLITS')
    if env_splits:
        search_dirs.append(env_splits)
    if root:
        search_dirs.append(root)
    search_dirs.append('/kaggle/input/imagenet100-cmc')

    def _find_opt(fname):
        for d in search_dirs:
            p = os.path.join(d, fname)
            if os.path.isfile(p):
                return p
        return None

    std_tr = _find_opt('imageNet_100_LT_train.txt')
    std_te = _find_opt('ImageNet_100_test.txt')
    cmc_tr = _find_opt('imageNet_100_LT_train_cmc.txt')
    cmc_te = _find_opt('ImageNet_100_test_cmc.txt')

    use_cmc = False
    if cmc_tr is not None:
        with open(cmc_tr, encoding='utf-8') as f:
            first_cmc = f.readline().strip().split()[0]
        if root and os.path.isfile(os.path.join(root, first_cmc)):
            use_cmc = True
        elif std_tr is not None:
            with open(std_tr, encoding='utf-8') as f:
                first_std = f.readline().strip().split()[0]
            std_exists = bool(root and os.path.isfile(os.path.join(root, first_std)))
            if not std_exists and root:
                p_parts = first_std.replace('\\', '/').strip('/').split('/')
                if len(p_parts) >= 3:
                    std_exists = resolve_in_synset_dir(os.path.join(root, p_parts[0], p_parts[1]), p_parts[2]) is not None
            if not std_exists:
                use_cmc = True
        else:
            use_cmc = True

    if use_cmc and cmc_tr is not None:
        te = cmc_te or std_te
        if te is not None:
            return cmc_tr, te
    if std_tr is not None and std_te is not None:
        return std_tr, std_te
    if cmc_tr is not None and cmc_te is not None:
        return cmc_tr, cmc_te
    raise FileNotFoundError(
        f'Could not find ImageNet-100 split txt files in {search_dirs}'
    )


def get_train_val_indices(train_dataset, val_split=0.2):

    train_classes = list(set(train_dataset.targets))

    # Get train/test indices
    train_idxs = []
    val_idxs = []
    for cls in train_classes:

        cls_idxs = np.where(np.array(train_dataset.targets) == cls)[0]

        v_ = np.random.choice(cls_idxs, replace=False, size=((int(val_split * len(cls_idxs))),))
        t_ = [x for x in cls_idxs if x not in v_]

        train_idxs.extend(t_)
        val_idxs.extend(v_)

    return train_idxs, val_idxs


def get_imagenet_100_datasets(train_transform, test_transform, train_classes=range(50),
                              prop_train_labels=0.5, split_train_val=False, seed=0,
                              imb_ratio=None):
    """ImageNet-100 Long-Tail loader matching BaCon's protocol 100%.

    Uses BaCon's fixed split files (splits/imagenet100/imageNet_100_LT_train_cmc.txt:
    12,205 LT train images, 100 classes; ImageNet_100_test_cmc.txt: 5,000 balanced
    test images), 50 Known (0..49) / 50 Novel (50..99), anno_ratio=50, split seed=416.
    RNG states are saved and restored around the fixed split seed so training seeds
    (0, 1, 2, ...) remain independent.
    """
    root = os.environ.get('SIMGCD_IMAGENET_ROOT') or imagenet_root
    txt_path, test_txt_path = resolve_imagenet100_split_txts(root)

    total_class = 100
    anno_ratio = 50
    split_seed = 416

    whole_training_set = LT_Dataset(root=root, txt=txt_path, transform=train_transform)
    whole_training_set.target_transform = None

    known_classes_list = list(train_classes)
    unknown_classes_list = list(range(len(known_classes_list), total_class))
    whole_known_classes_set = _subsample_lt_classes(deepcopy(whole_training_set), known_classes_list)

    # Save RNG states so fixed BaCon split_seed=416 does not overwrite training seed
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        torch.manual_seed(split_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(split_seed)
            torch.cuda.manual_seed_all(split_seed)
        np.random.seed(split_seed)

        labeled_known_idxs = []
        unlabeled_known_idxs = []
        known_targets_arr = np.asarray(whole_known_classes_set.targets)
        for cls in np.unique(known_targets_arr):
            cls_idxs = np.where(known_targets_arr == cls)[0]
            v_ = np.random.choice(cls_idxs, replace=False,
                                  size=(int((1 - anno_ratio / 100) * len(cls_idxs)),))
            t_ = [x for x in cls_idxs if x not in v_]
            labeled_known_idxs.extend(t_)
            unlabeled_known_idxs.extend(v_)
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)

    lt_labeled_known_dataset = _subsample_lt_dataset(deepcopy(whole_known_classes_set), labeled_known_idxs)
    lt_unlabeled_known_dataset = _subsample_lt_dataset(deepcopy(whole_known_classes_set), unlabeled_known_idxs)
    lt_unlabeled_unknown_dataset = _subsample_lt_classes(deepcopy(whole_training_set), unknown_classes_list)

    test_dataset = LT_Dataset(root=root, txt=test_txt_path, transform=test_transform)

    train_dataset_labelled = lt_labeled_known_dataset
    train_dataset_unlabelled = _concat_lt_datasets([lt_unlabeled_known_dataset, lt_unlabeled_unknown_dataset])

    return {
        'train_labelled': train_dataset_labelled,
        'train_unlabelled': train_dataset_unlabelled,
        'val': None,
        'test': test_dataset,
    }


def get_imagenet_1k_datasets(train_transform, test_transform, train_classes=range(500),
                             prop_train_labels=0.5, split_train_val=False, seed=0):

    np.random.seed(seed)

    # Init entire training set
    whole_training_set = ImageNetBase(root=os.path.join(imagenet_root, 'train'), transform=train_transform)

    # Get labelled training set which has subsampled classes, then subsample some indices from that
    train_dataset_labelled = subsample_classes(deepcopy(whole_training_set), include_classes=train_classes)
    subsample_indices = subsample_instances(train_dataset_labelled, prop_indices_to_subsample=prop_train_labels)
    train_dataset_labelled = subsample_dataset(train_dataset_labelled, subsample_indices)

    # Split into training and validation sets
    train_idxs, val_idxs = get_train_val_indices(train_dataset_labelled)
    train_dataset_labelled_split = subsample_dataset(deepcopy(train_dataset_labelled), train_idxs)
    val_dataset_labelled_split = subsample_dataset(deepcopy(train_dataset_labelled), val_idxs)
    val_dataset_labelled_split.transform = test_transform

    # Get unlabelled data
    unlabelled_indices = set(whole_training_set.uq_idxs) - set(train_dataset_labelled.uq_idxs)
    train_dataset_unlabelled = subsample_dataset(deepcopy(whole_training_set), np.array(list(unlabelled_indices)))

    # Get test set for all classes
    test_dataset = ImageNetBase(root=os.path.join(imagenet_root, 'val'), transform=test_transform)

    # Either split train into train and val or use test set as val
    train_dataset_labelled = train_dataset_labelled_split if split_train_val else train_dataset_labelled
    val_dataset_labelled = val_dataset_labelled_split if split_train_val else None

    all_datasets = {
        'train_labelled': train_dataset_labelled,
        'train_unlabelled': train_dataset_unlabelled,
        'val': val_dataset_labelled,
        'test': test_dataset,
    }

    return all_datasets


if __name__ == '__main__':

    x = get_imagenet_100_datasets(None, None, split_train_val=False,
                                  train_classes=range(50), prop_train_labels=0.5)

    print('Printing lens...')
    for k, v in x.items():
        if v is not None:
            print(f'{k}: {len(v)}')

    print('Printing labelled and unlabelled overlap...')
    print(set.intersection(set(x['train_labelled'].uq_idxs), set(x['train_unlabelled'].uq_idxs)))
    print('Printing total instances in train...')
    print(len(set(x['train_labelled'].uq_idxs)) + len(set(x['train_unlabelled'].uq_idxs)))

    print(f'Num Labelled Classes: {len(set(x["train_labelled"].targets))}')
    print(f'Num Unlabelled Classes: {len(set(x["train_unlabelled"].targets))}')
    print(f'Len labelled set: {len(x["train_labelled"])}')
    print(f'Len unlabelled set: {len(x["train_unlabelled"])}')
