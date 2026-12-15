"""Tiny stand-ins for CPU tests: a 12-block ViT with the DINOv2 API and a
synthetic long-tailed GCD dataset with the SimGCD dataset interface.
Nothing here is used by training code."""
import numpy as np
import torch
import torch.nn as nn

from data.data_utils import MergedDataset

IMG = 32
PATCH = 8
DIM = 32


class _Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, 2, batch_first=True)
        self.norm2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


class TinyViT(nn.Module):
    """DINOv2-like API: prepare_tokens_with_masks, flat .blocks (12), .norm,
    forward -> normed CLS. Param names blocks.<i>.* like the hub model."""

    def __init__(self, d=DIM, depth=12):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, d, PATCH, PATCH)
        n = (IMG // PATCH) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d))
        self.pos_embed = nn.Parameter(torch.randn(1, n + 1, d) * 0.02)
        self.blocks = nn.ModuleList([_Block(d) for _ in range(depth)])
        self.norm = nn.LayerNorm(d)
        self.num_register_tokens = 0

    def prepare_tokens_with_masks(self, x, masks=None):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1)
        return x + self.pos_embed

    def forward(self, x):
        x = self.prepare_tokens_with_masks(x)
        for b in self.blocks:
            x = b(x)
        return self.norm(x)[:, 0]


class FakeGCD(torch.utils.data.Dataset):
    """targets/uq_idxs/transform/target_transform like the SimGCD datasets.
    Class c images = fixed random pattern_c + noise; raw class ids are
    shuffled so target_transform is a real (non-identity) remap."""

    def __init__(self, raw_targets, patterns, uq_idxs, seed):
        self.targets = list(int(t) for t in raw_targets)
        self.uq_idxs = np.asarray(uq_idxs)
        self.patterns = patterns
        rng = np.random.RandomState(seed)
        self.noise_seed = rng.randint(0, 10 ** 6, size=len(self.targets))
        self.transform = None
        self.target_transform = None

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(int(self.noise_seed[i]))
        img = self.patterns[self.targets[i]] + 0.3 * torch.randn(3, IMG, IMG, generator=g)
        if self.transform is not None:
            img = self.transform(img)
        t = self.targets[i]
        if self.target_transform is not None:
            t = self.target_transform(t)
        return img, t, self.uq_idxs[i]


def train_tf(x):
    """'augmentation': random flip + jitter (differs on every call)."""
    if torch.rand(1).item() < 0.5:
        x = x.flip(-1)
    return x + 0.05 * torch.randn_like(x)


def test_tf(x):
    return x


def make_fake_splits(n_known=6, n_novel=4, seed=0):
    """Long-tailed: class k has ~ 40 * 0.6**k unlabeled+labeled images."""
    rng = np.random.RandomState(seed)
    n_cls = n_known + n_novel
    raw_ids = rng.permutation(np.arange(100, 100 + n_cls))          # raw ids != training ids
    known_raw, novel_raw = sorted(raw_ids[:n_known].tolist()), sorted(raw_ids[n_known:].tolist())
    g = torch.Generator().manual_seed(seed)
    patterns = {int(r): torch.randn(3, IMG, IMG, generator=g) for r in raw_ids}
    lab_t, unl_t = [], []
    for k, r in enumerate(known_raw + novel_raw):
        n = max(4, int(40 * 0.6 ** (k % 5)))
        if r in known_raw:
            n_lab = max(2, n // 2)
            lab_t += [r] * n_lab
            unl_t += [r] * (n - n_lab)
        else:
            unl_t += [r] * n
    test_t = [r for r in known_raw + novel_raw for _ in range(6)]
    lab = FakeGCD(lab_t, patterns, np.arange(len(lab_t)), seed + 1)
    unl = FakeGCD(unl_t, patterns, np.arange(len(lab_t), len(lab_t) + len(unl_t)), seed + 2)
    test = FakeGCD(test_t, patterns, np.arange(len(test_t)), seed + 3)
    return known_raw, novel_raw, lab, unl, test


def install_fakes(train_mod, n_known=6, n_novel=4):
    """Monkeypatch train.py so main() runs on CPU with the fakes."""
    import backbone_adapter
    from copy import deepcopy
    known_raw, novel_raw, lab, unl, test = make_fake_splits(n_known, n_novel)

    def fake_get_class_splits(args):
        args.image_size = IMG
        args.train_classes = known_raw
        args.unlabeled_classes = novel_raw
        return args

    def fake_get_datasets(name, train_transform, test_transform, args):
        if getattr(args, 'imb_ratio', None) is not None:
            raise ValueError('fake dataset has no imb split')
        mapping = {c: i for i, c in enumerate(list(args.train_classes) + list(args.unlabeled_classes))}
        tt = (lambda x: mapping[x])
        datasets = {'train_labelled': deepcopy(lab), 'train_unlabelled': deepcopy(unl), 'test': deepcopy(test)}
        for d in datasets.values():
            d.target_transform = tt
        datasets['train_labelled'].transform = train_transform
        datasets['train_unlabelled'].transform = train_transform
        datasets['test'].transform = test_transform
        train_dataset = MergedDataset(deepcopy(datasets['train_labelled']), deepcopy(datasets['train_unlabelled']))
        unl_test = deepcopy(datasets['train_unlabelled'])
        unl_test.transform = test_transform
        return train_dataset, datasets['test'], unl_test, datasets

    def fake_get_transform(kind, image_size=32, args=None):
        return train_tf, test_tf

    train_mod.get_class_splits = fake_get_class_splits
    train_mod.get_datasets = fake_get_datasets
    train_mod.get_transform = fake_get_transform
    backbone_adapter.load_backbone = lambda name='x', pretrained=True: TinyViT()
    backbone_adapter.backbone_spec = lambda name: {'feat_dim': DIM, 'patch_size': PATCH, 'image_size': IMG}
    return known_raw, novel_raw
