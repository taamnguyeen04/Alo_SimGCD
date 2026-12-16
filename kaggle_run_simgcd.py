"""Kaggle-side runner for SimGCD + ProtoTail (simgcd-fix-v1).

Same role as BaCon's kaggle_run_bacon.py:
  1. locate the dataset under /kaggle/input (or an extracted archive) and
     export the SIMGCD_*_ROOT env vars that config.py reads, building a small
     symlink shim when the Kaggle layout differs from what the loader expects;
  2. find an offline DINOv2 bundle (hubconf.py + dinov2_vitb14*.pth) and set
     SIMGCD_DINO_REPO / SIMGCD_DINO_WEIGHTS (else torch.hub downloads online);
  3. pip-guard loguru;
  4. build ONE command for train.py with the official SimGCD recipe + the
     config mapping below, validate every flag against train.py, and run it
     with cwd = bundle root (so data_uq_idxs_bacon/ and data/ssb_splits resolve).

Local check (no Kaggle needed):
    python kaggle_run_simgcd.py --dataset-name cub --imb-ratio 10 --config Full --dry-run
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
_DATASET_ALIASES = {
    "cub": "cub", "cub200": "cub",
    "car": "scars", "cars": "scars", "scars": "scars", "stanford_cars": "scars",
    "air": "aircraft", "aircraft": "aircraft", "fgvc_aircraft": "aircraft",
    "cifar100": "cifar100", "cifar-100": "cifar100",
    "cifar10": "cifar10", "cifar-10": "cifar10",
    "imagenet": "imagenet_100", "imagenet100": "imagenet_100",
    "imagenet-100": "imagenet_100", "imagenet_100": "imagenet_100",
    "herb": "herbarium_19", "herb19": "herbarium_19",
    "herbarium": "herbarium_19", "herbarium19": "herbarium_19",
    "herbarium-19": "herbarium_19", "herbarium_19": "herbarium_19",
}
# Official SimGCD memax weights (scripts/run_*.sh)
MEMAX = {"cub": 2.0, "scars": 1.0, "aircraft": 1.0, "cifar100": 4.0, "cifar10": 1.0,
         "imagenet_100": 1.0, "herbarium_19": 1.0}
# Datasets whose loader reads data_uq_idxs_bacon long-tail splits in THIS repo
# (prefers unified SSB-LT split *_ssb_* when present, falling back to legacy).
IMB_SPLIT_DIR = {
    "cub": ("cub200_ssb_k100_imb{imb}", "cub200_k100_imb{imb}"),
    "scars": ("cars196_ssb_k98_imb{imb}", "cars196_k98_imb{imb}"),
    "aircraft": ("aircraft_ssb_k50_imb{imb}", "aircraft_k80_imb{imb}"),
    "herbarium_19": ("herbarium19_k341_imb{imb}",),
}


def resolve_imb_split_dir(bundle_root, dataset_name, imb_ratio):
    tpls = IMB_SPLIT_DIR.get(dataset_name)
    if tpls is None:
        return None
    if isinstance(tpls, str):
        tpls = (tpls,)
    for tpl in tpls:
        cand = bundle_root / "data_uq_idxs_bacon" / tpl.format(imb=imb_ratio)
        if cand.is_dir():
            return cand
    return bundle_root / "data_uq_idxs_bacon" / tpls[0].format(imb=imb_ratio)
# Datasets with fixed long-tail split files (e.g. splits/imagenet100/*.txt; --imb-ratio optional)
FIXED_LT_DATASETS = {"imagenet_100"}
ENV_VAR = {"cub": "SIMGCD_CUB_ROOT", "scars": "SIMGCD_SCARS_ROOT", "aircraft": "SIMGCD_AIRCRAFT_ROOT",
           "cifar100": "SIMGCD_CIFAR100_ROOT", "cifar10": "SIMGCD_CIFAR10_ROOT",
           "imagenet_100": "SIMGCD_IMAGENET_ROOT", "herbarium_19": "SIMGCD_HERBARIUM_ROOT"}

# Paper configurations (names identical to BaCon's CONFIG_MAPPING) + controls.
PSEUDO_FLAGS = ["--enable_pseudo_labeling", "--pseudo_mode", "1", "--enable_novel_pseudo"]
CONFIG_MAPPING = {
    "Base":                [],
    "XCE":                 ["--xce_weight", "0.5"],                       # dose control for aux CE
    "Pseudo":              PSEUDO_FLAGS,
    "Prototype":           ["--use_parts", "--ablate_adaptive_capacity"],
    "Prototype_Tailaware": ["--use_parts"],
    "Full_wo_Tail":        ["--use_parts", "--ablate_adaptive_capacity"] + PSEUDO_FLAGS,
    "Full":                ["--use_parts"] + PSEUDO_FLAGS,
}

# LP-FT recipes (appended AFTER CONFIG_MAPPING[config] so any config can combine with any recipe)
RECIPES = {
    "none": [],
    "hw":   ["--head_warmup_epochs", "5", "--bb_ramp_epochs", "3", "--bb_lr_scale", "1.0"],
    "m1":   ["--head_warmup_epochs", "5", "--bb_ramp_epochs", "3", "--bb_lr_scale", "0.2"],
    "lr02": ["--head_warmup_epochs", "0", "--bb_ramp_epochs", "0", "--bb_lr_scale", "0.2"],
}

KAGGLE_INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
SHIM = WORK / "simgcd_data"
EXTRACT_DIR = WORK / "extracted"
_SCAN_DEPTH = 7


def map_dataset_name(name):
    key = name.strip().lower()
    if key not in _DATASET_ALIASES:
        raise SystemExit(f"[runner] dataset '{name}' not wired for Kaggle in this repo "
                         f"(choose from {sorted(set(_DATASET_ALIASES.values()))})")
    return _DATASET_ALIASES[key]


# ---------------------------------------------------------------------------
# /kaggle/input scan + finders
# ---------------------------------------------------------------------------
def scan_roots(roots):
    dirs, files = [], []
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


def _shallowest(paths):
    return sorted(set(paths), key=lambda p: (len(p.parts), str(p)))


def _has_images(d, limit=20):
    try:
        for i, e in enumerate(os.scandir(d)):
            if e.is_file() and e.name.lower().endswith((".jpg", ".jpeg", ".png")):
                return True
            if i > limit:
                break
    except OSError:
        pass
    return False


def _link(target, link):
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink() or link.exists():
        return
    try:
        link.symlink_to(target, target_is_directory=Path(target).is_dir())
    except OSError:
        if os.name != "nt":
            raise
        if Path(target).is_dir():
            shutil.copytree(target, link)
        else:
            shutil.copy2(target, link)


def locate_cub(dirs, files):
    by_dir = {}
    for f in files:
        if f.name in ("images.txt", "image_class_labels.txt", "train_test_split.txt"):
            by_dir.setdefault(f.parent, set()).add(f.name)
    cands = [d for d, s in by_dir.items() if len(s) == 3 and (d / "images").is_dir()]
    if not cands:
        return None
    d = _shallowest(cands)[0]
    if d.name == "CUB_200_2011":
        return d.parent
    _link(d, SHIM / "cub" / "CUB_200_2011")       # loader joins root/CUB_200_2011/...
    return SHIM / "cub"


def locate_scars(dirs, files):
    # (a) official layout: <root>/devkit/*.mat + cars_train/ + cars_test/
    for d in _shallowest(dirs):
        if (d / "devkit" / "cars_train_annos.mat").is_file() and \
                (d / "devkit" / "cars_test_annos_withlabels.mat").is_file() and \
                (d / "cars_train").is_dir() and (d / "cars_test").is_dir():
            return d
    # (b) Kaggle repack: anno_{train,test}.csv + car_data/car_data/{train,test}
    for d in _shallowest(dirs):
        if (d / "anno_train.csv").is_file() and (d / "anno_test.csv").is_file() and \
                (d / "car_data" / "car_data" / "train").is_dir():
            return d
    # (c) official files scattered: build devkit/ + cars_train/ + cars_test/ shim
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


def locate_aircraft(dirs, files):
    for d in _shallowest(dirs):
        if d.name == "fgvc-aircraft-2013b" and (d / "data" / "images_variant_trainval.txt").is_file():
            return d
    for f in files:
        if f.name == "images_variant_trainval.txt" and f.parent.name == "data":
            return f.parent.parent
    return None


def locate_cifar(folder):
    def _f(dirs, files):
        for d in _shallowest(dirs):
            if d.name == folder:
                return d.parent                 # torchvision root = parent of cifar-*-python
        return None
    return _f


_SYNSET_RE = re.compile(r"^n\d+$")


def locate_imagenet100(dirs, files):
    """Locate ImageNet-100 or unify multi-part Kaggle layout (minhtmnguyntrn/imagenet100-cmc).

    If a single parent already contains complete train/ (>=100 synsets) and val/
    (>=100 synsets), returns it directly. Otherwise symlinks all discovered
    train/<synset> and val/<synset> across part01..05 into
    <WORK>/data/imagenet100/{train,val}/<synset>.
    """
    train_dirs = []
    val_dirs = []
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

    # Fast path: single already-unified root with all 100 train + 100 val synsets
    val_by_parent = {d.parent: syns for d, syns in val_dirs}
    for d, t_syns in train_dirs:
        v_syns = val_by_parent.get(d.parent, [])
        if len(t_syns) >= 100 and len(v_syns) >= 100:
            return d.parent

    if not train_dirs or not val_dirs:
        return None

    unified = WORK / "data" / "imagenet100"
    n_train = n_val = 0
    for d, syns in train_dirs:
        for syn in syns:
            dst = unified / "train" / syn.name
            if not (dst.is_symlink() or dst.exists()):
                _link(syn, dst)
                n_train += 1
    for d, syns in val_dirs:
        for syn in syns:
            dst = unified / "val" / syn.name
            if not (dst.is_symlink() or dst.exists()):
                _link(syn, dst)
                n_val += 1

    # Also link split .txt files from dataset if present as fallback
    for f in files:
        if f.name in ("imageNet_100_LT_train_cmc.txt", "ImageNet_100_test_cmc.txt",
                      "imageNet_100_LT_train.txt", "ImageNet_100_test.txt"):
            _link(f, unified / f.name)

    tot_tr = sum(1 for c in (unified / "train").iterdir() if c.is_dir()) if (unified / "train").is_dir() else 0
    tot_va = sum(1 for c in (unified / "val").iterdir() if c.is_dir()) if (unified / "val").is_dir() else 0
    if tot_tr > 0 and tot_va > 0:
        print(f"[data-locate] unified ImageNet-100 at {unified} "
              f"(train={tot_tr} synsets, val={tot_va} synsets; linked +{n_train}/+{n_val})", flush=True)
        return unified
    return None


def locate_herbarium19(dirs, files):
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


FINDERS = {"cub": locate_cub, "scars": locate_scars, "aircraft": locate_aircraft,
           "cifar100": locate_cifar("cifar-100-python"), "cifar10": locate_cifar("cifar-10-batches-py"),
           "imagenet_100": locate_imagenet100, "herbarium_19": locate_herbarium19}
_HINTS = {"cub": ("cub", "bird"), "scars": ("car",), "aircraft": ("aircraft", "fgvc"),
          "cifar100": ("cifar",), "cifar10": ("cifar",), "imagenet_100": ("imagenet",),
          "herbarium_19": ("herb",)}


def maybe_extract_archives(dataset, files):
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    done = False
    for f in files:
        low = f.name.lower()
        if not low.endswith((".zip", ".tar", ".tar.gz", ".tgz")):
            continue
        if not any(t in low for t in _HINTS.get(dataset, ())):
            continue
        out = EXTRACT_DIR / f.name.split(".")[0]
        if out.exists():
            done = True
            continue
        print(f"[data-locate] extracting {f} -> {out}", flush=True)
        try:
            out.mkdir(parents=True, exist_ok=True)
            if low.endswith(".zip"):
                with zipfile.ZipFile(f) as z:
                    z.extractall(out)
            else:
                with tarfile.open(f, "r:gz" if low.endswith(("gz", "tgz")) else "r:") as t:
                    t.extractall(out)
            done = True
        except Exception as e:  # noqa: BLE001
            print(f"[data-locate] extraction failed for {f}: {e}", flush=True)
    return EXTRACT_DIR if done else None


def find_dino_offline(dirs, files):
    repo = weights = None
    hub = [f.parent for f in files if f.name == "hubconf.py"]
    hub = [d for d in hub if "dinov2" in str(d).lower()] or hub
    if hub:
        repo = _shallowest(hub)[0]
    w = [f for f in files if f.name.startswith("dinov2_vitb14") and f.name.endswith(".pth")
         and "reg" not in f.name and "linear" not in f.name]
    if w:
        weights = _shallowest(w)[0]
    return repo, weights


# ---------------------------------------------------------------------------
# Command
# ---------------------------------------------------------------------------
def known_train_flags(bundle_root):
    text = (bundle_root / "train.py").read_text(encoding="utf-8")
    return set(re.findall(r"add_argument\('([^']+)'", text))


def build_command(a):
    cmd = [sys.executable, "train.py",
           "--dataset_name", a.dataset_name,
           "--batch_size", str(a.batch_size),
           "--grad_from_block", "11",
           "--epochs", str(a.epochs),
           "--num_workers", str(a.num_workers),
           "--use_ssb_splits",
           "--sup_weight", "0.35",
           "--weight_decay", "5e-5",
           "--transform", "imagenet",
           "--lr", str(a.lr),
           "--eval_funcs", "v2",
           "--warmup_teacher_temp", "0.07",
           "--teacher_temp", "0.04",
           "--warmup_teacher_temp_epochs", str(min(30, a.epochs)),
           "--memax_weight", str(a.memax_weight if a.memax_weight is not None else MEMAX[a.dataset_name]),
           "--backbone", a.backbone,
           "--exp_root", a.exp_root_base,
           "--exp_name", a.run_name,
           "--exact_log_dir",
           "--eval_primary", a.eval_primary,
           "--eval_freq", str(a.eval_freq),
           "--save_freq", str(a.save_freq),
           "--kmeans_eval_freq", str(a.kmeans_eval_freq),
           "--no_tqdm",
           "--print_freq", "50"]
    if a.imb_ratio is not None:
        cmd += ["--imb_ratio", str(a.imb_ratio)]
    if a.seed is not None and a.seed >= 0:
        cmd += ["--seed", str(a.seed)]
    if a.time_budget_hours and a.time_budget_hours > 0:
        cmd += ["--max_hours", str(a.time_budget_hours)]
    if a.fp16:
        cmd.append("--fp16")
    if a.resume_ckpt:
        cmd += ["--resume", a.resume_ckpt]
    cmd += CONFIG_MAPPING[a.config]
    cmd += RECIPES[getattr(a, "recipe", "none")]
    if a.use_momentum_teacher:
        cmd += ["--use_momentum_teacher", "--teacher_m0", str(a.teacher_m0)]
    if a.aux_detach_global:
        cmd.append("--aux_detach_global")
    if a.aux_detach_patches:
        cmd.append("--aux_detach_patches")
    if a.extra_args:
        cmd += a.extra_args.split()
    return cmd


def validate(cmd, bundle_root, a):
    known = known_train_flags(bundle_root)
    bad = [c for c in cmd if c.startswith("--") and c not in known]
    if bad:
        raise SystemExit(f"[runner] unknown train.py flags: {bad}")
    if a.imb_ratio is not None and a.dataset_name not in FIXED_LT_DATASETS:
        split_dir = resolve_imb_split_dir(bundle_root, a.dataset_name, a.imb_ratio)
        if split_dir is None:
            raise SystemExit(f"[runner] --imb-ratio is not wired for {a.dataset_name} in this repo "
                             "(only cub, scars, aircraft, imagenet_100). Refusing to train a balanced split under an imb name.")
        if not split_dir.is_dir():
            raise SystemExit(f"[runner] missing split dir {split_dir} in the bundle")
    if a.dataset_name == "imagenet_100":
        sp_dir = bundle_root / "splits" / "imagenet100"
        if not ((sp_dir / "imageNet_100_LT_train_cmc.txt").is_file()
                or (sp_dir / "imageNet_100_LT_train.txt").is_file()):
            print("[runner] WARN: splits/imagenet100/*.txt not in bundle; relying on /kaggle/input/imagenet100-cmc/",
                  flush=True)
    if ("--aux_detach_global" in cmd or "--aux_detach_patches" in cmd) and "--use_parts" not in cmd:
        raise SystemExit("[runner] --aux-detach-* needs a parts config (Prototype*/Full*)")


def main():
    p = argparse.ArgumentParser(description="Run SimGCD (+ProtoTail) train.py on Kaggle")
    p.add_argument("--dataset-name", dest="dataset_name", required=True)
    p.add_argument("--imb-ratio", dest="imb_ratio", type=int, default=None,
                   help="BaCon long-tail split (cub: 1/10/20/50, scars: 10). Omit = balanced SSB split.")
    p.add_argument("--config", choices=list(CONFIG_MAPPING), default="Base")
    p.add_argument("--recipe", choices=list(RECIPES), default="none")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", dest="batch_size", type=int, default=128)
    p.add_argument("--num-workers", dest="num_workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--memax-weight", dest="memax_weight", type=float, default=None)
    p.add_argument("--backbone", default="dinov2_vitb14")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-primary", dest="eval_primary", default="head",
                   choices=["head", "global", "km_cls", "km_concat"])
    p.add_argument("--eval-freq", dest="eval_freq", type=int, default=10,
                   help="Head/global eval every N epochs (+ last epoch). Zero training impact.")
    p.add_argument("--save-freq", dest="save_freq", type=int, default=10,
                   help="Save resumable model.pt every N epochs (+ last epoch & timeout).")
    p.add_argument("--kmeans-eval-freq", dest="kmeans_eval_freq", type=int, default=20,
                   help="K-means diagnostics every N epochs (CPU K-means is slow on Kaggle); final eval always runs")
    p.add_argument("--time-budget-hours", dest="time_budget_hours", type=float, default=8.5)
    p.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True,
                   help="Safe AMP FP16 (forward in fp16, all losses in fp32). Use --no-fp16 for pure fp32.")
    p.add_argument("--use-momentum-teacher", dest="use_momentum_teacher", action="store_true")
    p.add_argument("--teacher-m0", dest="teacher_m0", type=float, default=0.996)
    p.add_argument("--aux-detach-global", dest="aux_detach_global", action="store_true")
    p.add_argument("--aux-detach-patches", dest="aux_detach_patches", action="store_true")
    p.add_argument("--resume-ckpt", dest="resume_ckpt", default="")
    p.add_argument("--extra-args", dest="extra_args", default="")
    p.add_argument("--run-name", dest="run_name", default="")
    p.add_argument("--exp-root-base", dest="exp_root_base", default="outputs")
    p.add_argument("--dry-run", dest="dry_run", action="store_true")
    a = p.parse_args()

    a.dataset_name = map_dataset_name(a.dataset_name)
    if not a.run_name:
        a.run_name = f"simgcd_{a.dataset_name}_{a.config}" + (f"_imb{a.imb_ratio}" if a.imb_ratio else "") \
                     + (f"_s{a.seed}" if a.seed is not None and a.seed >= 0 else "") \
                     + (f"_{a.recipe}" if a.recipe != "none" else "")
    bundle_root = Path(__file__).resolve().parent
    os.chdir(bundle_root)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    on_kaggle = KAGGLE_INPUT.is_dir()
    if on_kaggle:
        for module, pkg in (("loguru", "loguru"),):
            try:
                __import__(module)
            except ImportError:
                print(f"[pip-guard] installing {pkg}", flush=True)
                subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)
        dirs, files = scan_roots([KAGGLE_INPUT])
        root = FINDERS[a.dataset_name](dirs, files)
        if root is None:
            extra = maybe_extract_archives(a.dataset_name, files)
            if extra is not None:
                dirs, files = scan_roots([KAGGLE_INPUT, extra])
                root = FINDERS[a.dataset_name](dirs, files)
        if root is None:
            print(f"[data-locate] ERROR: cannot find '{a.dataset_name}' under /kaggle/input. Tree:")
            for d in _shallowest(dirs)[:150]:
                print("   ", d)
            sys.exit(2)
        env[ENV_VAR[a.dataset_name]] = str(root)
        print(f"[data-locate] {ENV_VAR[a.dataset_name]}={root}")
        repo, weights = find_dino_offline(dirs, files)
        if repo is not None:
            env["SIMGCD_DINO_REPO"] = str(repo)
            print(f"[dino-offline] SIMGCD_DINO_REPO={repo}")
            if weights is not None:
                env["SIMGCD_DINO_WEIGHTS"] = str(weights)
                print(f"[dino-offline] SIMGCD_DINO_WEIGHTS={weights}")
        else:
            print("[dino-offline] none found -> torch.hub download (Internet must be ON)")

    cmd = build_command(a)
    validate(cmd, bundle_root, a)
    print("[Kaggle Runner] run:", a.run_name)
    print("[Kaggle Runner] command:\n  " + " ".join(cmd) + "\n", flush=True)
    if a.dry_run:
        print("[dry-run] command built and validated; not executing.")
        return
    rc = subprocess.run(cmd, env=env).returncode
    fm = bundle_root / a.exp_root_base / "simgcd" / "log" / a.run_name / "final_metrics.json"
    if fm.is_file():
        print("\n[Kaggle Runner] final_metrics.json:")
        print(json.dumps(json.load(open(fm)), indent=1)[:4000])
    else:
        print("\n[Kaggle Runner] no final_metrics.json (run incomplete or crashed) -> resume or check log.txt")
    sys.exit(rc)


if __name__ == "__main__":
    main()
