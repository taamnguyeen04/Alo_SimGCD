"""Run SimGCD (+M1 / ProtoTail) directly on a Linux GPU server with Kaggle parity.

Reuses MEMAX, CONFIG_MAPPING, RECIPES, build_command, and validate from
kaggle_run_simgcd.py so every run uses the exact same flags (--fp16,
--eval_freq, --save_freq, unified *_ssb_* splits, etc.) as Kaggle.

Examples (nrc-a6000, 3x RTX A6000):
    nohup python tools/server_run.py --gpu 0 --exp m1 --dataset in100 --seed 0 --tag eb \\
      --output-dir /media/RAID5Array/backup_home/tindd4/Alo_SimGCD/ebward_outputs --no-tee \\
      > /media/RAID5Array/backup_home/tindd4/Alo_SimGCD/ebward_logs/simgcd-m1-in100-s0-eb.log 2>&1 &

    nohup python tools/server_run.py --gpu 1 --exp m1 --dataset cub --imb-ratio 10 --seed 0 --tag eb \\
      --data-root /media/RAID5Array/backup_home/tindd4/Alo_SimGCD/data \\
      --output-dir /media/RAID5Array/backup_home/tindd4/Alo_SimGCD/ebward_outputs --no-tee \\
      > /media/RAID5Array/backup_home/tindd4/Alo_SimGCD/ebward_logs/simgcd-m1-cub-i10-s0-eb.log 2>&1 &
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from kaggle_run_simgcd import (  # noqa: E402
    CONFIG_MAPPING,
    ENV_VAR,
    FIXED_LT_DATASETS,
    MEMAX,
    RECIPES,
    build_command,
    map_dataset_name,
    resolve_imb_split_dir,
    validate,
)

SERVER_BASE = Path("/media/RAID5Array/backup_home/tindd4/Alo_SimGCD")

EXP_SPECS: dict[str, tuple[str, str]] = {
    "base": ("Base", "none"),
    "m1": ("Base", "m1"),
    "base-m1": ("Base", "m1"),
    "hw": ("Base", "hw"),
    "lr02": ("Base", "lr02"),
    "xce": ("XCE", "none"),
    "xce-m1": ("XCE", "m1"),
    "pseudo": ("Pseudo", "none"),
    "pseudo-m1": ("Pseudo", "m1"),
    "proto": ("Prototype", "none"),
    "proto-m1": ("Prototype", "m1"),
    "prototail": ("Prototype_Tailaware", "none"),
    "prototail-m1": ("Prototype_Tailaware", "m1"),
    "full-wo-tail": ("Full_wo_Tail", "none"),
    "full-wo-tail-m1": ("Full_wo_Tail", "m1"),
    "full": ("Full", "none"),
    "full-m1": ("Full", "m1"),
}

SHORT_DATASET = {
    "imagenet_100": "in100",
    "cub": "cub",
    "scars": "cars",
    "aircraft": "aircraft",
    "cifar100": "cifar100",
    "cifar10": "cifar10",
    "herbarium_19": "herb19",
}

SERVER_DATA_CANDIDATES: dict[str, tuple[Path, ...]] = {
    "imagenet_100": (SERVER_BASE / "imagenet100", SERVER_BASE / "data" / "imagenet100"),
    "cifar100": (SERVER_BASE / "cifar100", SERVER_BASE / "data" / "cifar100"),
    "cifar10": (SERVER_BASE / "cifar10", SERVER_BASE / "data" / "cifar10"),
    "cub": (SERVER_BASE / "data", SERVER_BASE / "data" / "cub", SERVER_BASE / "cub", SERVER_BASE),
    "scars": (SERVER_BASE / "data" / "cars", SERVER_BASE / "cars", SERVER_BASE / "data" / "stanford_cars"),
    "aircraft": (
        SERVER_BASE / "data" / "fgvc-aircraft-2013b",
        SERVER_BASE / "fgvc-aircraft-2013b",
        SERVER_BASE / "data" / "aircraft" / "fgvc-aircraft-2013b",
        SERVER_BASE / "data" / "aircraft",
    ),
    "herbarium_19": (
        SERVER_BASE / "herbarium19",
        SERVER_BASE / "data" / "herbarium19",
        SERVER_BASE / "herbarium_19",
        SERVER_BASE / "data" / "herbarium_19",
        SERVER_BASE / "Herbarium 19",
        SERVER_BASE / "data" / "Herbarium 19",
    ),
}


def _normalize_data_root(dataset_name: str, path: Path) -> Path:
    if dataset_name == "cub" and path.name == "CUB_200_2011" and (path / "images.txt").is_file():
        return path.parent
    if dataset_name == "aircraft" and (path / "fgvc-aircraft-2013b" / "data" / "images_variant_trainval.txt").is_file():
        return path / "fgvc-aircraft-2013b"
    return path


def _auto_data_root(dataset_name: str) -> Path | None:
    env_key = ENV_VAR.get(dataset_name)
    if env_key and os.environ.get(env_key):
        p = _normalize_data_root(dataset_name, Path(os.environ[env_key]))
        if p.is_dir():
            return p
    for cand in SERVER_DATA_CANDIDATES.get(dataset_name, ()):
        if dataset_name == "cub":
            if (cand / "CUB_200_2011" / "images.txt").is_file():
                return cand
        elif dataset_name == "aircraft":
            if (cand / "data" / "images_variant_trainval.txt").is_file():
                return cand
            if (cand / "fgvc-aircraft-2013b" / "data" / "images_variant_trainval.txt").is_file():
                return cand / "fgvc-aircraft-2013b"
        elif cand.is_dir():
            return cand
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", default="m1", choices=sorted(EXP_SPECS),
                        help="Experiment shortcut (default: m1 = Base + LP-FT M1)")
    parser.add_argument("--config", choices=list(CONFIG_MAPPING), default=None,
                        help="Optional explicit SimGCD config override")
    parser.add_argument("--recipe", choices=list(RECIPES), default=None,
                        help="Optional explicit LP-FT recipe override")
    parser.add_argument("--dataset", required=True,
                        help="in100 | cub | cars | aircraft | herbarium19 | cifar100 | cifar10")
    parser.add_argument("--imb-ratio", type=int, default=None,
                        help="Long-tail IR for cub/cars/aircraft (e.g. 10 or 20); omit for in100")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="eb")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--memax-weight", type=float, default=None)
    parser.add_argument("--backbone", default="dinov2_vitb14",
                        choices=["dino_vitb16", "dinov2_vitb14", "dinov2_vitb14_reg"])
    parser.add_argument("--eval-primary", default="head", choices=["head", "global", "km_cls", "km_concat"])
    parser.add_argument("--eval-freq", type=int, default=10)
    parser.add_argument("--save-freq", type=int, default=10)
    parser.add_argument("--kmeans-eval-freq", type=int, default=20)
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-momentum-teacher", action="store_true", default=False)
    parser.add_argument("--teacher-m0", type=float, default=0.996)
    parser.add_argument("--aux-detach-global", action="store_true", default=False)
    parser.add_argument("--aux-detach-patches", action="store_true", default=False)
    parser.add_argument("--resume", default="")
    parser.add_argument("--extra-args", default="")
    parser.add_argument("--gpu", type=str, default=None, help="CUDA_VISIBLE_DEVICES value (e.g. 0, 1, 2)")
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--log-dir", type=str, default=None)
    parser.add_argument("--no-tee", action="store_true", help="Do not write a separate log file in --log-dir")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print the launch command without training")
    args = parser.parse_args()

    raw_ds = "imagenet_100" if args.dataset.strip().lower() in ("in100", "in-100", "in_100") else args.dataset
    dataset_name = map_dataset_name(raw_ds)
    if dataset_name in FIXED_LT_DATASETS:
        imb_ratio = None
    else:
        imb_ratio = args.imb_ratio

    exp_cfg, exp_recipe = EXP_SPECS[args.exp]
    config_name = args.config or exp_cfg
    recipe_name = args.recipe or exp_recipe

    ds_short = SHORT_DATASET.get(dataset_name, dataset_name)
    imb_part = f"-i{imb_ratio}" if imb_ratio is not None else ""
    slug = f"simgcd-{args.exp}-{ds_short}{imb_part}-s{args.seed}-{args.tag}"

    if args.output_dir:
        output_dir = Path(args.output_dir)
    elif SERVER_BASE.is_dir():
        output_dir = SERVER_BASE / "ebward_outputs"
    else:
        output_dir = REPO / "dev_outputs"

    if args.log_dir:
        log_dir = Path(args.log_dir)
    elif SERVER_BASE.is_dir():
        log_dir = SERVER_BASE / "ebward_logs"
    else:
        log_dir = REPO / "logs"

    if args.data_root:
        data_root: Path | None = _normalize_data_root(dataset_name, Path(args.data_root))
    else:
        data_root = _auto_data_root(dataset_name)

    if data_root is None and not args.dry_run:
        raise SystemExit(
            f"[ServerRun] Could not auto-detect --data-root for {dataset_name!r} "
            f"(checked {SERVER_DATA_CANDIDATES.get(dataset_name, ())}). Pass --data-root explicitly."
        )

    runner_ns = argparse.Namespace(
        dataset_name=dataset_name,
        imb_ratio=imb_ratio,
        config=config_name,
        recipe=recipe_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        lr=args.lr,
        memax_weight=args.memax_weight if args.memax_weight is not None else MEMAX[dataset_name],
        backbone=args.backbone,
        seed=args.seed,
        eval_primary=args.eval_primary,
        eval_freq=args.eval_freq,
        save_freq=args.save_freq,
        kmeans_eval_freq=args.kmeans_eval_freq,
        time_budget_hours=0.0,
        fp16=args.fp16,
        use_momentum_teacher=args.use_momentum_teacher,
        teacher_m0=args.teacher_m0,
        aux_detach_global=args.aux_detach_global,
        aux_detach_patches=args.aux_detach_patches,
        resume_ckpt=args.resume,
        extra_args=args.extra_args,
        run_name=slug,
        exp_root_base=str(output_dir),
    )

    cmd = build_command(runner_ns)
    validate(cmd, REPO, runner_ns)

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env_var = ENV_VAR.get(dataset_name)
    if env_var and data_root is not None:
        env[env_var] = str(data_root)

    split_dir = resolve_imb_split_dir(REPO, dataset_name, imb_ratio) if imb_ratio is not None else None
    gpu_info = f"CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}" if "CUDA_VISIBLE_DEVICES" in env else "CUDA_VISIBLE_DEVICES=<default>"
    print(f"[ServerRun:SimGCD] slug={slug} | {gpu_info}", flush=True)
    print(f"[ServerRun:SimGCD] {env_var}={data_root or '<pass --data-root on server>'}", flush=True)
    if split_dir is not None:
        print(f"[ServerRun:SimGCD] split_dir={split_dir.name}", flush=True)
    print(f"[ServerRun:SimGCD] output_dir={output_dir}", flush=True)
    if not args.no_tee:
        print(f"[ServerRun:SimGCD] log_file={log_dir / f'{slug}.log'}", flush=True)
    print("[Runner] cwd:", REPO, flush=True)
    print("[Runner] launch:", " ".join(cmd), flush=True)

    if args.dry_run:
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    if args.no_tee:
        res = subprocess.run(cmd, cwd=str(REPO), env=env)
        print("[Runner] exit code:", res.returncode, flush=True)
        sys.exit(res.returncode)

    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{slug}.log"
    with log_path.open("w", encoding="utf-8", buffering=1) as log_handle:
        log_handle.write(f"[Runner] launch: {' '.join(cmd)}\n")
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            errors="replace",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_handle.write(line)
        rc = proc.wait()
        footer = f"[Runner] exit code: {rc}\n"
        sys.stdout.write(footer)
        log_handle.write(footer)
    sys.exit(rc)


if __name__ == "__main__":
    main()
