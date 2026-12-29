"""Step 12b: puts ImageNet-100-LT or Herbarium 19 into the training store, already resized. CPU only, runs inside the Kaggle kernel.
  python cache_images.py --set in100 --input /kaggle/input --store /tmp/v8f_store --work worktree_v8
  python cache_images.py --set herb  --input /kaggle/input --store /tmp/v8f_store --work worktree_v8

Why: both transforms of the trainers begin with Resize(256, bicubic). For big Herbarium scans that step and the JPEG decoding take more time than the
GPU. Here every image goes through the SAME torchvision Resize once and is kept without loss (PNG data under the original file name), so the trainer's own
Resize then has nothing to do and its input is bit-identical. That is checked at the end on 40 images. An image that is already 256 on its short side is
only linked. The list files, the class folders and the order of the files do not change, so D_L, D_U and Test are those of the earlier runs.
"""
import argparse
import json
import multiprocessing as mp
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

SIDE = 256  # int(224 / 0.875), the first step of data/augmentations
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".ppm", ".tif", ".tiff"}


def rgb(path):
    with open(path, "rb") as f:
        return Image.open(f).convert("RGB")


def one(pair):
    src, dst = pair
    if os.path.lexists(dst):
        return 0
    a = rgb(src)
    b = TF.resize(a, SIDE, InterpolationMode.BICUBIC)
    if b.size == a.size:
        os.symlink(os.path.abspath(src), dst)
        return 1
    tmp = f"{dst}.part{os.getpid()}"
    b.save(tmp, format="PNG", compress_level=1)
    os.replace(tmp, dst)
    return 2


def walk(root, depth=8):
    """Folders of the Kaggle input, breadth first. A folder that holds images is not entered further."""
    todo = [(Path(root), 0)]
    while todo:
        d, k = todo.pop(0)
        try:
            ent = sorted(os.scandir(d), key=lambda e: e.name)
        except OSError:
            continue
        subs = [e.name for e in ent if e.is_dir()]
        yield d, subs
        if k < depth and len(subs) < 90:  # class folders (100 synsets, 683 species) are not entered
            todo += [(d / s, k + 1) for s in subs]


def pairs_in100(a, store):
    """The same way of finding the images as kaggle_run_simgcd.locate_imagenet100, then the loader's own list files and path rules."""
    raw, out = store / "raw_in100", store / "data" / "imagenet"
    seen = {"train": {}, "val": {}}
    for d, subs in walk(a.input):
        if d.name in seen:
            for s in subs:
                if re.fullmatch(r"n\d{8}", s):
                    seen[d.name].setdefault(s, d / s)
    print({k: len(v) for k, v in seen.items()}, "synset folders found", flush=True)
    assert min(len(v) for v in seen.values()) >= 100, "ImageNet-100 is not under the input folder: attach minhtmnguyntrn/imagenet100-cmc"
    for part, syn in seen.items():
        (raw / part).mkdir(parents=True, exist_ok=True)
        for s, p in syn.items():
            if not (raw / part / s).exists():
                os.symlink(p, raw / part / s)
    sys.path.insert(0, str(Path(a.work).resolve()))
    from data.imagenet import resolve_imagenet100_split_txts
    from data.LT_dataset import LT_Dataset
    pairs, info, real = [], {}, []
    for name, txt, want in zip(("train", "test"), resolve_imagenet100_split_txts(str(raw)), (12205, 5000)):
        with open(txt, encoding="utf-8") as f:
            rel = [x.split()[0] for x in f if len(x.split()) >= 2]
        src = LT_Dataset(root=str(raw), txt=txt).img_path
        lost = [r for r, s in zip(rel, src) if not os.path.isfile(s)]
        assert len(rel) == len(src) == want and not lost, f"{name}: {len(rel)} lines, expected {want}; {len(lost)} images missing, for example {lost[:3]}"
        pairs += list(zip(src, (str(out / r) for r in rel)))
        real.append([os.path.realpath(x) for x in src])
        info[name] = [os.path.basename(txt), want]
    info["same_image_twice"] = [len(r) - len(set(r)) for r in real] + [len(set(real[0]) & set(real[1]))]  # train, test, train and test: should be 0, 0, 0
    return pairs, info


def pairs_herb(a, store):
    out, hit, near = store / "data" / "herbarium", {}, []
    for d, subs in walk(a.input):
        low = str(d.relative_to(a.input)).lower()
        part = "small-validation" if "val" in d.name.lower() else "small-train" if "train" in d.name.lower() else ""
        if part and len(subs) == 683:
            hit.setdefault(part, d)
        elif part and len(subs) > 20:
            near.append(f"{low} ({len(subs)} folders)")
    print("found", {k: str(v) for k, v in hit.items()}, "| not used:", near or "none", flush=True)
    assert "small-train" in hit, "Herbarium 19 (683 class folders) is not under the input folder: attach parkjohnychae/herbarium-2019"
    pairs, info = [], {}
    for part, d in hit.items():
        n = 0
        for c in sorted(os.listdir(d)):
            if (d / c).is_dir():
                for r, _, fs in os.walk(d / c):
                    for f in fs:
                        if os.path.splitext(f)[1].lower() in EXT:
                            pairs.append((os.path.join(r, f), str(out / part / os.path.relpath(os.path.join(r, f), d))))
                            n += 1
        info[part] = n
    assert info["small-train"] == 34225, f"Herbarium train has {info['small-train']} images, expected 34225"
    info["test_is_du"] = "small-validation" not in hit
    return pairs, info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", required=True, choices=["in100", "herb"])
    p.add_argument("--input", required=True)
    p.add_argument("--store", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--procs", type=int, default=os.cpu_count() or 4)
    a = p.parse_args()
    t0, store = time.time(), Path(a.store).resolve()
    a.input = str(Path(a.input).resolve())
    pairs, info = (pairs_in100 if a.set == "in100" else pairs_herb)(a, store)
    for d in {os.path.dirname(x) for _, x in pairs}:
        os.makedirs(d, exist_ok=True)
    kind = np.zeros(3, int)
    with mp.get_context("fork").Pool(a.procs) as pool:
        for i, k in enumerate(pool.imap_unordered(one, pairs, chunksize=64), 1):
            kind[k] += 1
            if i % 10000 == 0:
                print(f"  {i}/{len(pairs)} images, {(time.time() - t0) / 60:.1f} min", flush=True)
    for s, d in random.Random(0).sample(pairs, min(40, len(pairs))):
        x, y = TF.resize(rgb(s), SIDE, InterpolationMode.BICUBIC), TF.resize(rgb(d), SIDE, InterpolationMode.BICUBIC)
        assert x.size == y.size and np.array_equal(np.asarray(x), np.asarray(y)), f"the cached copy of {s} differs"
    info.update(images=len(pairs), linked=int(kind[1]), resized=int(kind[2]), minutes=round((time.time() - t0) / 60, 1), check="40 images bit-identical")
    print("[CACHE]", json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
