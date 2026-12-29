"""Kaggle-side runner for SEAL + PLDA + Cap-Ward (CW) + SW-GCD.

Automatically locates dataset roots under /kaggle/input (supports CUB, Cars, Aircraft,
CIFAR-100, ImageNet-100 multi-part CMC layout, Herbarium-19, and RP2k), detects offline
DINOv2 bundles if mounted, runs sowf_a6000/train_seal_sowf.py, and finishes with
sowf_a6000/eval_full_mmf.py for full All/Old/New/Many/Med/Few/kFew/uFew metrics.

Local dry-run check (no Kaggle needed):
    python kaggle_run_seal.py --run_name test_cub --dataset cub --imb_ratio 10 --dry_run
"""
from __future__ import annotations

import argparse
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BUNDLE_ROOT = Path(__file__).resolve().parent
KAGGLE_INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
SHIM = WORK / "seal_data"
EXTRACT_DIR = WORK / "extracted"
_SCAN_DEPTH = 7

_DATASET_ALIASES: Dict[str, str] = {
    "cub": "cub", "cub200": "cub", "cub-200": "cub",
    "car": "scars", "cars": "scars", "scars": "scars", "stanford_cars": "scars",
    "air": "aircraft", "aircraft": "aircraft", "fgvc_aircraft": "aircraft",
    "cifar100": "cifar100", "cifar-100": "cifar100",
    "imagenet": "imagenet_100", "imagenet100": "imagenet_100",
    "imagenet-100": "imagenet_100", "imagenet_100": "imagenet_100",
    "herb": "herbarium_19", "herb19": "herbarium_19",
    "herbarium": "herbarium_19", "herbarium19": "herbarium_19",
    "herbarium-19": "herbarium_19", "herbarium_19": "herbarium_19",
    "rp2k": "rp2k",
}

IMB_SPLIT_DIR: Dict[str, Tuple[str, ...]] = {
    "cub": ("cub200_ssb_k100_imb{imb}", "cub200_k100_imb{imb}"),
    "scars": ("cars196_ssb_k98_imb{imb}", "cars196_k98_imb{imb}"),
    "aircraft": ("aircraft_ssb_k50_imb{imb}", "aircraft_k80_imb{imb}"),
}

ENV_VAR: Dict[str, str] = {
    "cub": "SEAL_CUB_ROOT",
    "scars": "SEAL_SCARS_ROOT",
    "aircraft": "SEAL_AIRCRAFT_ROOT",
    "cifar100": "SEAL_CIFAR100_ROOT",
    "imagenet_100": "SEAL_IMAGENET_ROOT",
    "herbarium_19": "SEAL_HERBARIUM_ROOT",
    "rp2k": "SEAL_RP2K_ROOT",
}

SIMGCD_ENV_VAR: Dict[str, str] = {
    "cub": "SIMGCD_CUB_ROOT",
    "scars": "SIMGCD_SCARS_ROOT",
    "aircraft": "SIMGCD_AIRCRAFT_ROOT",
    "cifar100": "SIMGCD_CIFAR100_ROOT",
    "imagenet_100": "SIMGCD_IMAGENET_ROOT",
    "herbarium_19": "SIMGCD_HERBARIUM_ROOT",
    "rp2k": "SIMGCD_RP2K_ROOT",
}


def map_dataset_name(name: str) -> str:
    key = name.strip().lower()
    if key not in _DATASET_ALIASES:
        raise SystemExit(
            f"[runner] Unsupported dataset '{name}' (choose from {sorted(set(_DATASET_ALIASES.values()))})"
        )
    return _DATASET_ALIASES[key]


def resolve_imb_split_dir(bundle_root: Path, dataset_name: str, imb_ratio: int) -> Optional[Path]:
    tpls = IMB_SPLIT_DIR.get(dataset_name)
    if tpls is None:
        return None
    for tpl in tpls:
        cand = bundle_root / "data_uq_idxs_bacon" / tpl.format(imb=int(imb_ratio))
        if cand.is_dir():
            return cand
    return bundle_root / "data_uq_idxs_bacon" / tpls[0].format(imb=int(imb_ratio))


def scan_roots(roots: List[Path]) -> Tuple[List[Path], List[Path]]:
    dirs: List[Path] = []
    files: List[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        stack = [(root, 0)]
        while stack:
            d, depth = stack.pop()
            dirs.append(d)
            try:
                entries = list(os.scandir(d))
            except OSError:
                continue
            n_files = 0
            for e in entries:
                if e.is_dir(follow_symlinks=False):
                    if depth < _SCAN_DEPTH:
                        stack.append((Path(e.path), depth + 1))
                elif e.is_file(follow_symlinks=False):
                    n_files += 1
                    if n_files <= 50 or not e.name.lower().endswith((".jpg", ".jpeg", ".png")):
                        files.append(Path(e.path))
    return dirs, files


def _shallowest(paths: List[Path]) -> List[Path]:
    return sorted(set(paths), key=lambda p: (len(p.parts), str(p)))


def _has_images(d: Path, limit: int = 20) -> bool:
    try:
        for i, e in enumerate(os.scandir(d)):
            if e.is_file() and e.name.lower().endswith((".jpg", ".jpeg", ".png")):
                return True
            if i > limit:
                break
    except OSError:
        pass
    return False


def _link(target: Path, link: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        return
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except OSError:
        if os.name != "nt":
            raise
        if target.is_dir():
            shutil.copytree(target, link)
        else:
            shutil.copy2(target, link)


def locate_cub(dirs: List[Path], files: List[Path]) -> Optional[Path]:
    by_dir: Dict[Path, set] = {}
    for f in files:
        if f.name in ("images.txt", "image_class_labels.txt", "train_test_split.txt"):
            by_dir.setdefault(f.parent, set()).add(f.name)
    cands = [d for d, s in by_dir.items() if len(s) == 3 and (d / "images").is_dir()]
    if not cands:
        return None
    d = _shallowest(cands)[0]
    if d.name == "CUB_200_2011":
        return d.parent
    _link(d, SHIM / "cub" / "CUB_200_2011")
    return SHIM / "cub"


def locate_scars(dirs: List[Path], files: List[Path]) -> Optional[Path]:
    for d in _shallowest(dirs):
        if (
            (d / "devkit" / "cars_train_annos.mat").is_file()
            and (d / "devkit" / "cars_test_annos_withlabels.mat").is_file()
            and (d / "cars_train").is_dir()
            and (d / "cars_test").is_dir()
        ):
            return d
    for d in _shallowest(dirs):
        if (
            (d / "anno_train.csv").is_file()
            and (d / "anno_test.csv").is_file()
            and (d / "car_data" / "car_data" / "train").is_dir()
        ):
            return d
    mats = {f.name: f for f in files if f.name in ("cars_train_annos.mat", "cars_test_annos_withlabels.mat")}
    tr = [d for d in dirs if d.name == "cars_train" and _has_images(d)]
    te = [d for d in dirs if d.name == "cars_test" and _has_images(d)]
    if len(mats) == 2 and tr and te:
        root = SHIM / "scars"
        for name, f in mats.items():
            _link(f, root / "devkit" / name)
        _link(_shallowest(tr)[0], root / "cars_train")
        _link(_shallowest(te)[0], root / "cars_test")
        return root
    return None


def locate_aircraft(dirs: List[Path], files: List[Path]) -> Optional[Path]:
    for d in _shallowest(dirs):
        if d.name == "fgvc-aircraft-2013b" and (d / "data" / "images_variant_trainval.txt").is_file():
            return d
    for f in files:
        if f.name == "images_variant_trainval.txt" and f.parent.name == "data":
            return f.parent.parent
    return None


def locate_cifar100(dirs: List[Path], files: List[Path]) -> Optional[Path]:
    for d in _shallowest(dirs):
        if d.name == "cifar-100-python":
            return d.parent
    return None


_SYNSET_RE = re.compile(r"^n\d+$")


def locate_imagenet100(dirs: List[Path], files: List[Path]) -> Optional[Path]:
    train_dirs, val_dirs = [], []
    for d in _shallowest(dirs):
        if d.name not in ("train", "val"):
            continue
        try:
            syns = [c for c in d.iterdir() if c.is_dir() and _SYNSET_RE.match(c.name)]
        except OSError:
            continue
        if not syns:
            continue
        if d.name == "train":
            train_dirs.append((d, syns))
        else:
            val_dirs.append((d, syns))

    val_by_parent = {d.parent: syns for d, syns in val_dirs}
    for d, t_syns in train_dirs:
        if len(t_syns) >= 100 and len(val_by_parent.get(d.parent, [])) >= 100:
            return d.parent

    if not train_dirs or not val_dirs:
        return None

    unified = WORK / "data" / "imagenet100"
    n_tr = n_va = 0
    for d, syns in train_dirs:
        for syn in syns:
            dst = unified / "train" / syn.name
            if not (dst.is_symlink() or dst.exists()):
                _link(syn, dst)
                n_tr += 1
    for d, syns in val_dirs:
        for syn in syns:
            dst = unified / "val" / syn.name
            if not (dst.is_symlink() or dst.exists()):
                _link(syn, dst)
                n_va += 1

    for f in files:
        if f.name in (
            "imageNet_100_LT_train_cmc.txt",
            "ImageNet_100_test_cmc.txt",
            "imageNet_100_LT_train.txt",
            "ImageNet_100_test.txt",
        ):
            _link(f, unified / f.name)

    tot_tr = sum(1 for c in (unified / "train").iterdir() if c.is_dir()) if (unified / "train").is_dir() else 0
    tot_va = sum(1 for c in (unified / "val").iterdir() if c.is_dir()) if (unified / "val").is_dir() else 0
    if tot_tr > 0 and tot_va > 0:
        print(f"[data-locate] unified ImageNet-100 at {unified} (train={tot_tr}, val={tot_va}; +{n_tr}/+{n_va})", flush=True)
        return unified
    return None


def locate_herbarium19(dirs: List[Path], files: List[Path]) -> Optional[Path]:
    for d in _shallowest(dirs):
        for sub in (d / "small-train" / "small-train", d / "small-train", d / "train" / "train", d / "train", d):
            if not sub.is_dir():
                continue
            try:
                n_cls = sum(1 for c in sub.iterdir() if c.is_dir())
            except OSError:
                continue
            if n_cls == 683:
                return d
    return None


def locate_rp2k(dirs: List[Path], files: List[Path]) -> Optional[Path]:
    for f in _shallowest(files):
        if f.name == "meta.csv":
            return f.parent
    return None


FINDERS = {
    "cub": locate_cub,
    "scars": locate_scars,
    "aircraft": locate_aircraft,
    "cifar100": locate_cifar100,
    "imagenet_100": locate_imagenet100,
    "herbarium_19": locate_herbarium19,
    "rp2k": locate_rp2k,
}

_HINTS = {
    "cub": ("cub", "bird"),
    "scars": ("car",),
    "aircraft": ("aircraft", "fgvc"),
    "cifar100": ("cifar",),
    "imagenet_100": ("imagenet",),
    "herbarium_19": ("herb",),
    "rp2k": ("rp2k",),
}


def maybe_extract_archives(dataset: str, files: List[Path]) -> Optional[Path]:
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    hints = _HINTS.get(dataset, (dataset,))
    cands = [
        f for f in files
        if any(f.name.lower().endswith(ext) for ext in (".tgz", ".tar.gz", ".tar", ".zip"))
        and any(h in str(f).lower() for h in hints)
    ]
    if not cands:
        return None
    dest = EXTRACT_DIR / dataset
    dest.mkdir(parents=True, exist_ok=True)
    for arc in cands:
        print(f"[data-extract] extracting {arc} -> {dest}", flush=True)
        if arc.name.lower().endswith(".zip"):
            with zipfile.ZipFile(arc) as zf:
                zf.extractall(dest)
        else:
            with tarfile.open(arc) as tf:
                tf.extractall(dest)
    return dest


def find_dino_offline(dirs: List[Path], files: List[Path]) -> Tuple[Optional[Path], Optional[Path]]:
    repo = next((f.parent for f in _shallowest(files) if f.name == "hubconf.py" and "dinov2" in str(f).lower()), None)
    weights = next(
        (f for f in _shallowest(files) if f.suffix == ".pth" and "dinov2_vitb14" in f.name.lower()),
        None,
    )
    return repo, weights


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("Kaggle runner for SEAL + PLDA + Cap-Ward + SW-GCD")
    p.add_argument("--run_name", type=str, required=True)
    p.add_argument("--dataset", type=str, required=True)
    p.add_argument("--imb_ratio", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--grad_from_block", type=int, default=11)
    p.add_argument("--backbone_lr", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--model_name", type=str, default="vit_dino_v2", choices=["vit_dino_v2", "dinov2_vitb14_reg", "dinov2_vitb14"])
    p.add_argument("--srd_weight", type=float, default=0.0)
    p.add_argument("--sowf_mode", type=str, default="dual_pow", choices=["raw", "wiener", "dual_pow", "eb_sat"])
    p.add_argument("--sowf_beta", type=float, default=0.20)
    p.add_argument("--sowf_refresh", type=int, default=10)
    p.add_argument("--anchor_alpha", type=float, default=0.35)
    p.add_argument("--srd_tau_s", type=float, default=0.15)
    p.add_argument("--srd_tau_t", type=float, default=0.10)
    p.add_argument("--val_frac", type=float, default=0.0)
    p.add_argument("--adaptive_srd", action="store_true", default=False)
    p.add_argument("--auto_match_tau", action="store_true", default=False)
    p.add_argument("--eval_epochs", type=str, default="30,60,100,200")
    p.add_argument("--out_root", type=str, default="/kaggle/working/seal_sowf_out")
    p.add_argument("--dry_run", action="store_true", default=False)
    return p


def main() -> None:
    a, extra_args = build_parser().parse_known_args()
    ds = map_dataset_name(a.dataset)
    os.chdir(str(BUNDLE_ROOT))

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"

    on_kaggle = KAGGLE_INPUT.is_dir()
    if on_kaggle:
        dirs, files = scan_roots([KAGGLE_INPUT])
        root = FINDERS[ds](dirs, files)
        if root is None:
            extra = maybe_extract_archives(ds, files)
            if extra is not None:
                dirs, files = scan_roots([KAGGLE_INPUT, extra])
                root = FINDERS[ds](dirs, files)
        if root is None and ds == "cifar100":
            root = WORK / "data" / "cifar100"
            root.mkdir(parents=True, exist_ok=True)
            print(f"[data-locate] cifar100 fallback auto-download dir={root}", flush=True)
        if root is None:
            print(f"[data-locate] ERROR: cannot find '{ds}' under /kaggle/input. Top dirs:", flush=True)
            for d in _shallowest(dirs)[:100]:
                print("  ", d, flush=True)
            sys.exit(2)
        env[ENV_VAR[ds]] = str(root)
        env[SIMGCD_ENV_VAR[ds]] = str(root)
        print(f"[data-locate] {ENV_VAR[ds]}={root}", flush=True)

        repo, weights = find_dino_offline(dirs, files)
        if repo is not None:
            env["SIMGCD_DINO_REPO"] = str(repo)
            print(f"[dino-offline] SIMGCD_DINO_REPO={repo}", flush=True)
            if weights is not None:
                env["SIMGCD_DINO_WEIGHTS"] = str(weights)
                print(f"[dino-offline] SIMGCD_DINO_WEIGHTS={weights}", flush=True)
    else:
        a.out_root = str(BUNDLE_ROOT / "seal_kaggle_dryrun")

    trainer = "sowf_a6000/train_seal_sowf.py"
    cmd = [
        sys.executable, "-u", trainer,
        "--run_name", a.run_name,
        "--dataset", ds,
        "--seed", str(a.seed),
        "--epochs", str(a.epochs),
        "--batch_size", str(a.batch_size),
        "--num_workers", str(a.num_workers),
        "--grad_from_block", str(a.grad_from_block),
        "--backbone_lr", str(a.backbone_lr),
        "--lr", str(a.lr),
        "--model_name", a.model_name,
        "--srd_weight", str(a.srd_weight),
        "--sowf_mode", a.sowf_mode,
        "--sowf_beta", str(a.sowf_beta),
        "--sowf_refresh", str(a.sowf_refresh),
        "--anchor_alpha", str(a.anchor_alpha),
        "--srd_tau_s", str(a.srd_tau_s),
        "--srd_tau_t", str(a.srd_tau_t),
        "--val_frac", str(a.val_frac),
        "--eval_epochs", a.eval_epochs,
        "--out_root", a.out_root,
    ]
    if a.imb_ratio is not None:
        cmd += ["--imb_ratio", str(a.imb_ratio)]
    if a.adaptive_srd:
        cmd.append("--adaptive_srd")
    if a.auto_match_tau:
        cmd.append("--auto_match_tau")
    if extra_args:
        cmd.extend(extra_args)

    print("[Kaggle SEAL Runner] cmd:\n  " + " ".join(cmd), flush=True)
    if a.dry_run:
        py_compile.compile(str(BUNDLE_ROOT / trainer), doraise=True)
        src = (BUNDLE_ROOT / trainer).read_text(encoding="utf-8")
        known = set(re.findall(r'add_argument\(\s*["\'](--[A-Za-z0-9_]+)["\']', src))
        bad = [c for c in cmd[3:] if c.startswith("--") and c not in known]
        if bad:
            print(f"[dry-run] UNKNOWN FLAGS in {trainer}: {bad}", flush=True)
            sys.exit(1)
        print("[dry-run] OK", flush=True)
        return

    rc = subprocess.run(cmd, env=env).returncode
    if rc != 0:
        sys.exit(rc)

    print("\n[Kaggle SEAL Runner] Computing full Many/Med/Few + kFew/uFew table...", flush=True)
    subprocess.run(
        [sys.executable, "-u", "sowf_a6000/eval_full_mmf.py", "--out_root", a.out_root, "--include_du"],
        env=env,
        check=False,
    )
    sm = Path(a.out_root) / a.run_name / "summary.json"
    if sm.is_file():
        print("\n[Kaggle SEAL Runner] summary.json:", flush=True)
        print(json.dumps(json.loads(sm.read_text(encoding="utf-8")), indent=2)[:4000], flush=True)


if __name__ == "__main__":
    main()
