from data.data_utils import MergedDataset

from data.cifar import get_cifar_10_datasets, get_cifar_100_datasets
from data.herbarium_19 import get_herbarium_datasets
from data.stanford_cars import get_scars_datasets
from data.imagenet import get_imagenet_100_datasets, get_imagenet_1k_datasets
from data.cub import get_cub_datasets
from data.fgvc_aircraft import get_aircraft_datasets
from data.rp2k import get_rp2k_datasets

from copy import deepcopy
import inspect
import pickle
import os

from config import osr_split_dir


get_dataset_funcs = {
    'cifar10': get_cifar_10_datasets,
    'cifar100': get_cifar_100_datasets,
    'imagenet_100': get_imagenet_100_datasets,
    'imagenet_1k': get_imagenet_1k_datasets,
    'herbarium_19': get_herbarium_datasets,
    'cub': get_cub_datasets,
    'aircraft': get_aircraft_datasets,
    'scars': get_scars_datasets,
    # RP2k: mất cân bằng TỰ NHIÊN, không dùng file .pt. get_rp2k_datasets có
    # tham số imb_ratio=None chỉ để tương thích dispatch (truyền None),
    # nếu truyền số sẽ raise lỗi rõ ràng.
    'rp2k': get_rp2k_datasets
}


def get_datasets(dataset_name, train_transform, test_transform, args):

    """
    :return: train_dataset: MergedDataset which concatenates labelled and unlabelled
             test_dataset,
             unlabelled_train_examples_test,
             datasets
    """

    #
    if dataset_name not in get_dataset_funcs.keys():
        raise ValueError

    # Get datasets
    get_dataset_f = get_dataset_funcs[dataset_name]
    dataset_kwargs = dict(
        train_transform=train_transform,
        test_transform=test_transform,
        train_classes=args.train_classes,
        prop_train_labels=args.prop_train_labels,
        split_train_val=False,
    )
    if 'imb_ratio' in inspect.signature(get_dataset_f).parameters:
        dataset_kwargs['imb_ratio'] = getattr(args, 'imb_ratio', None)
    elif getattr(args, 'imb_ratio', None) is not None:
        # simgcd-fix-v1: never train a balanced split under an "-imbN" run name.
        raise ValueError(
            f"--imb_ratio {args.imb_ratio} is not supported for dataset '{dataset_name}' in this repo "
            f"(only cub, scars, aircraft, and imagenet_100 support LT splits). Drop --imb_ratio or add a loader.")

    datasets = get_dataset_f(**dataset_kwargs)
    # Set target transforms:
    target_transform_dict = {}
    for i, cls in enumerate(list(args.train_classes) + list(args.unlabeled_classes)):
        target_transform_dict[cls] = i
    target_transform = lambda x: target_transform_dict[x]

    for dataset_name, dataset in datasets.items():
        if dataset is not None:
            dataset.target_transform = target_transform

    # Train split (labelled and unlabelled classes) for training
    train_dataset = MergedDataset(labelled_dataset=deepcopy(datasets['train_labelled']),
                                  unlabelled_dataset=deepcopy(datasets['train_unlabelled']))

    test_dataset = datasets['test']
    unlabelled_train_examples_test = deepcopy(datasets['train_unlabelled'])
    unlabelled_train_examples_test.transform = test_transform

    return train_dataset, test_dataset, unlabelled_train_examples_test, datasets


def get_class_splits(args):

    # For FGVC datasets, optionally return bespoke splits
    if args.dataset_name in ('scars', 'cub', 'aircraft'):
        if hasattr(args, 'use_ssb_splits'):
            use_ssb_splits = args.use_ssb_splits
        else:
            use_ssb_splits = False

    # -------------
    # GET CLASS SPLITS
    # -------------
    if args.dataset_name == 'cifar10':

        args.image_size = 32
        args.train_classes = range(5)
        args.unlabeled_classes = range(5, 10)

    elif args.dataset_name == 'cifar100':

        args.image_size = 32
        args.train_classes = range(80)
        args.unlabeled_classes = range(80, 100)

    elif args.dataset_name == 'herbarium_19':

        args.image_size = 224
        if getattr(args, 'imb_ratio', None) is not None:
            from data.herbarium_19 import get_herbarium_imb_class_splits
            args.train_classes, args.unlabeled_classes = \
                get_herbarium_imb_class_splits(args.imb_ratio)
        else:
            herb_path_splits = os.path.join(osr_split_dir, 'herbarium_19_class_splits.pkl')

            with open(herb_path_splits, 'rb') as handle:
                class_splits = pickle.load(handle)

            args.train_classes = class_splits['Old']
            args.unlabeled_classes = class_splits['New']

    elif args.dataset_name == 'imagenet_100':

        args.image_size = 224
        args.train_classes = range(50)
        args.unlabeled_classes = range(50, 100)

    elif args.dataset_name == 'imagenet_1k':

        args.image_size = 224
        args.train_classes = range(500)
        args.unlabeled_classes = range(500, 1000)
    
    elif args.dataset_name == 'scars':

        args.image_size = 224

        if getattr(args, 'imb_ratio', None) is not None:
            # Same rule as CUB: eval identity follows the split, never SSB.
            # Takes precedence over --use_ssb_splits when both are given.
            from data.stanford_cars import get_scars_imb_class_splits
            args.train_classes, args.unlabeled_classes = \
                get_scars_imb_class_splits(args.imb_ratio)

        elif use_ssb_splits:

            split_path = os.path.join(osr_split_dir, 'scars_osr_splits.pkl')
            with open(split_path, 'rb') as handle:
                class_info = pickle.load(handle)

            args.train_classes = class_info['known_classes']
            open_set_classes = class_info['unknown_classes']
            args.unlabeled_classes = open_set_classes['Hard'] + open_set_classes['Medium'] + open_set_classes['Easy']

        else:

            args.train_classes = range(98)
            args.unlabeled_classes = range(98, 196)

    elif args.dataset_name == 'aircraft':

        args.image_size = 224
        if getattr(args, 'imb_ratio', None) is not None:
            from data.fgvc_aircraft import get_aircraft_imb_class_splits
            args.train_classes, args.unlabeled_classes = \
                get_aircraft_imb_class_splits(args.imb_ratio)

        elif use_ssb_splits:

            split_path = os.path.join(osr_split_dir, 'aircraft_osr_splits.pkl')
            with open(split_path, 'rb') as handle:
                class_info = pickle.load(handle)

            args.train_classes = class_info['known_classes']
            open_set_classes = class_info['unknown_classes']
            args.unlabeled_classes = open_set_classes['Hard'] + open_set_classes['Medium'] + open_set_classes['Easy']

        else:

            args.train_classes = range(50)
            args.unlabeled_classes = range(50, 100)

    elif args.dataset_name == 'cub':

        args.image_size = 224

        if getattr(args, 'imb_ratio', None) is not None:
            # Imb split carries its OWN known/novel assignment (random perm,
            # only ~45/100 overlap with SSB). Eval identity must follow the
            # split, otherwise Old/New are measured on the wrong classes.
            # Takes precedence over --use_ssb_splits when both are given.
            from data.cub import get_cub_imb_class_splits
            args.train_classes, args.unlabeled_classes = \
                get_cub_imb_class_splits(args.imb_ratio)

        elif use_ssb_splits:

            split_path = os.path.join(osr_split_dir, 'cub_osr_splits.pkl')
            with open(split_path, 'rb') as handle:
                class_info = pickle.load(handle)

            args.train_classes = class_info['known_classes']
            open_set_classes = class_info['unknown_classes']
            args.unlabeled_classes = open_set_classes['Hard'] + open_set_classes['Medium'] + open_set_classes['Easy']

        else:

            args.train_classes = range(100)
            args.unlabeled_classes = range(100, 200)

    elif args.dataset_name == 'rp2k':

        # RP2k: không có SSB splits, không có .pt imbalance.
        # Mặc định nửa-nửa trên canonical order (sorted instance_id).
        # N=2233 hiện tại -> 1116 known / 1117 novel. Đọc N động từ meta
        # để không hardcode khi dataset cập nhật; fallback 2233 nếu chưa có data.
        args.image_size = 224

        if getattr(args, 'imb_ratio', None) is not None:
            raise ValueError(
                'RP2k đã mất cân bằng tự nhiên, không dùng --imb_ratio. '
                'Hãy chạy với imb_ratio=None.')

        try:
            from data.rp2k import get_rp2k_default_splits
            args.train_classes, args.unlabeled_classes = get_rp2k_default_splits()
        except (ImportError, FileNotFoundError, ValueError) as e:
            # Chỉ fallback trên lỗi đọc meta (không có data / thiếu cột / import).
            # Nuốt mọi Exception ở đây sẽ che bug thật và im lặng gán sai
            # known/novel khi N thực tế != 2233 — kiểu lỗi âm thầm ảnh hưởng số.
            print(f'[rp2k] WARN: không đọc được split động ({type(e).__name__}: {e}); '
                  f'fallback cứng 1116/2233. Kiểm tra rp2k_root/meta.csv!')
            args.train_classes = range(1116)
            args.unlabeled_classes = range(1116, 2233)

    else:

        raise NotImplementedError

    return args
