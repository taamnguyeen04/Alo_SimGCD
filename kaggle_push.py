"""Push a SimGCD (+ProtoTail) training job to Kaggle GPU (same pattern as BaCon's kaggle_push.py).

Packs THIS repo's trainer (train.py + modules + data/ + util/ + the target
dataset's data_uq_idxs_bacon split) into a base64 zip inside run_script.py,
writes kernel-metadata.json and runs `kaggle kernels push` ("Save & Run All"
in the background; you can turn your PC off). Before pushing, the runner is
executed locally with --dry-run so a bad flag fails here, not after the GPU
queue.

Examples:
    python kaggle_push.py --dataset-name cub --imb-ratio 10 --config Base --seed 0
    python kaggle_push.py --dataset-name cub --imb-ratio 10 --config Full --seed 0
    python kaggle_push.py --dataset-name scars --imb-ratio 10 --config Full --seed 0 --dry-run
Results: kaggle kernels output <user>/<slug> -p <dir>
    -> outputs/simgcd/log/<run>/{log.txt, final_metrics.json, final_preds_*.npz, effective_config.json}
"""

import argparse
import base64
import io
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from kaggle_run_simgcd import CONFIG_MAPPING, FIXED_LT_DATASETS, IMB_SPLIT_DIR, RECIPES, map_dataset_name, resolve_imb_split_dir  # noqa: E402

CODE_FILES = ["kaggle_run_simgcd.py", "train.py", "lpft.py", "model.py", "part_modules.py", "pseudo.py",
              "teacher.py", "backbone_adapter.py", "dist_est.py", "config.py"]
CODE_DIRS = ["data", "util"]


def _get_active_kaggle_username():
    try:
        import kaggle  # noqa: F401
        cfg = getattr(kaggle.api, "config_values", {}) or {}
        if cfg.get("username"):
            return str(cfg["username"])
    except Exception:
        pass
    for k in ("KAGGLE_USERNAME", "KAGGLE_USER_NAME", "KAGGLE_USER"):
        if os.environ.get(k):
            return os.environ[k]
    kj = Path.home() / ".kaggle" / "kaggle.json"
    if kj.is_file():
        try:
            return str(json.load(open(kj, encoding="utf-8"))["username"])
        except Exception:
            pass
    return "minhtmnguyntrn"


def build_bundle_b64(dataset, imb_ratio):
    buf = io.BytesIO()
    n = 0
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        def add(path, arc):
            nonlocal n
            data = path.read_bytes()
            if path.suffix == ".py":
                compile(data, str(path), "exec")        # syntax check before shipping
            z.writestr(arc, data)
            n += 1

        for f in CODE_FILES:
            add(REPO / f, f)
        for d in CODE_DIRS:
            for root, dirs, files in os.walk(REPO / d):
                dirs[:] = [x for x in dirs if x != "__pycache__"]
                for f in sorted(files):
                    if f.endswith(".pyc"):
                        continue
                    p = Path(root) / f
                    add(p, p.relative_to(REPO).as_posix())
        if imb_ratio is not None and dataset in IMB_SPLIT_DIR:
            split = resolve_imb_split_dir(REPO, dataset, imb_ratio)
            for p in sorted(split.iterdir()):
                if p.is_file():
                    add(p, p.relative_to(REPO).as_posix())
        if dataset == "imagenet_100":
            sp_dir = REPO / "splits" / "imagenet100"
            if sp_dir.is_dir():
                for p in sorted(sp_dir.iterdir()):
                    if p.is_file():
                        add(p, p.relative_to(REPO).as_posix())
    raw = buf.getvalue()
    print(f"[bundle] {n} files, {len(raw) / 1024:.1f} KB zipped")
    return base64.b64encode(raw).decode("ascii")


def main():
    ap = argparse.ArgumentParser(description="Push SimGCD (+ProtoTail) training to Kaggle GPU")
    ap.add_argument("--dataset-name", "--dataset_name", dest="dataset_name", default="cub")
    ap.add_argument("--imb-ratio", "--imb_ratio", dest="imb_ratio", type=int, default=None,
                    help="cub: 1/10/20/50, scars: 10. Omit for the balanced SSB split.")
    ap.add_argument("--config", choices=list(CONFIG_MAPPING), default="Base")
    ap.add_argument("--recipe", choices=list(RECIPES), default="none")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=128)
    ap.add_argument("--num-workers", "--num_workers", dest="num_workers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backbone", default="dinov2_vitb14")
    ap.add_argument("--eval-primary", dest="eval_primary", default="head",
                    choices=["head", "global", "km_cls", "km_concat"])
    ap.add_argument("--eval-freq", dest="eval_freq", type=int, default=10)
    ap.add_argument("--save-freq", dest="save_freq", type=int, default=10)
    ap.add_argument("--kmeans-eval-freq", dest="kmeans_eval_freq", type=int, default=20)
    ap.add_argument("--time-budget-hours", dest="time_budget_hours", type=float, default=8.5)
    ap.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True,
                    help="Safe AMP FP16 (forward fp16, losses fp32). Pass --no-fp16 for pure fp32.")
    ap.add_argument("--use-momentum-teacher", dest="use_momentum_teacher", action="store_true")
    ap.add_argument("--aux-detach-global", dest="aux_detach_global", action="store_true")
    ap.add_argument("--aux-detach-patches", dest="aux_detach_patches", action="store_true")
    ap.add_argument("--resume-ckpt", dest="resume_ckpt", default="",
                    help="in-container path, e.g. /kaggle/input/<ds>/outputs/simgcd/log/<run>/checkpoints/model.pt")
    ap.add_argument("--extra-args", dest="extra_args", default="", help="raw extra train.py flags")
    ap.add_argument("--exp-name-suffix", dest="exp_name_suffix", default="")
    ap.add_argument("--kaggle-user", dest="kaggle_user", default=None)
    ap.add_argument("--dataset-slug", dest="dataset_slug", default="nguyntrnminhtm/gcd-data")
    ap.add_argument("--extra-datasets", dest="extra_datasets", default=None,
                    help="comma list, e.g. an offline DINOv2 bundle dataset")
    ap.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true")
    a = ap.parse_args()

    ds = map_dataset_name(a.dataset_name)
    if a.imb_ratio is not None and ds not in IMB_SPLIT_DIR and ds not in FIXED_LT_DATASETS:
        ap.error(f"--imb-ratio not wired for {ds} in this repo (only {sorted(set(IMB_SPLIT_DIR) | FIXED_LT_DATASETS)})")
    variant = a.config + ("_dg" if a.aux_detach_global else "") + ("_dp" if a.aux_detach_patches else "") \
        + ("_t" if a.use_momentum_teacher else "")
    run_ds = ds.replace("_", "")
    split_tag = f"_imb{a.imb_ratio}" if a.imb_ratio is not None else ("_lt" if ds in FIXED_LT_DATASETS else "_ssb")
    run_name = f"simgcd_{run_ds}_{variant}{split_tag}" \
        + f"_s{a.seed}" + (f"_{a.recipe}" if a.recipe != "none" else "") \
        + (f"_{a.exp_name_suffix}" if a.exp_name_suffix else "")
    slug = run_name.lower().replace("_", "-")
    user = a.kaggle_user or _get_active_kaggle_username()

    runner_args = ["kaggle_run_simgcd.py", "--dataset-name", ds, "--config", a.config,
                   "--epochs", str(a.epochs), "--batch-size", str(a.batch_size),
                   "--num-workers", str(a.num_workers), "--lr", str(a.lr), "--seed", str(a.seed),
                   "--backbone", a.backbone, "--eval-primary", a.eval_primary,
                   "--eval-freq", str(a.eval_freq), "--save-freq", str(a.save_freq),
                   "--time-budget-hours", str(a.time_budget_hours), "--run-name", run_name,
                   "--kmeans-eval-freq", str(a.kmeans_eval_freq),
                   "--fp16" if a.fp16 else "--no-fp16"]
    if a.recipe != "none":
        runner_args += ["--recipe", a.recipe]
    if a.imb_ratio is not None:
        runner_args += ["--imb-ratio", str(a.imb_ratio)]
    for flag, on in (("--use-momentum-teacher", a.use_momentum_teacher),
                     ("--aux-detach-global", a.aux_detach_global),
                     ("--aux-detach-patches", a.aux_detach_patches)):
        if on:
            runner_args.append(flag)
    if a.resume_ckpt:
        runner_args += ["--resume-ckpt", a.resume_ckpt]
    if a.extra_args:
        runner_args += ["--extra-args", a.extra_args]

    print("[dry-run validation] runner builds the exact train.py command:")
    v = subprocess.run([sys.executable, str(REPO / "kaggle_run_simgcd.py"), *runner_args[1:], "--dry-run"],
                       cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(((v.stdout or "") + (v.stderr or "")).strip())
    if v.returncode != 0:
        print("\n[ERROR] runner validation failed — not pushing.")
        sys.exit(1)

    staging = REPO / "build_kaggle_kernel"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    b64 = build_bundle_b64(ds, a.imb_ratio)
    if len(b64) > 900_000:
        print(f"[WARN] bundle is {len(b64)} chars — close to Kaggle's script size limit")

    script = f'''# Self-contained SimGCD (+ProtoTail) runner for Kaggle GPU ({run_name})
import base64, io, os, subprocess, sys, zipfile
BUNDLE_B64 = """{b64}"""
target = os.getcwd()
with zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE_B64.encode("ascii")))) as z:
    z.extractall(target)
print("[Kaggle Bootstrap] unpacked:", sorted(os.listdir(target)), flush=True)
cmd = [sys.executable] + {json.dumps(runner_args)}
print("[Kaggle Bootstrap] launching:", " ".join(cmd), flush=True)
sys.exit(subprocess.run(cmd).returncode)
'''
    (staging / "run_script.py").write_text(script, encoding="utf-8")

    sources = []
    for s in (a.dataset_slug or "").split(",") + (a.extra_datasets or "").split(","):
        s = s.strip()
        if s and s not in sources:
            sources.append(s)
    if ds == "imagenet_100":
        in100_slug = "minhtmnguyntrn/imagenet100-cmc"
        if in100_slug in sources:
            sources.remove(in100_slug)
        sources.insert(0, in100_slug)
    elif ds == "herbarium_19":
        herb_slug = "parkjohnychae/herbarium-2019"
        if herb_slug in sources:
            sources.remove(herb_slug)
        sources.insert(0, herb_slug)
    meta = {"id": f"{user}/{slug}", "title": run_name[:50], "code_file": "run_script.py",
            "language": "python", "kernel_type": "script", "is_private": "true",
            "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true",
            "dataset_sources": sources, "competition_sources": [], "kernel_sources": []}
    (staging / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("=" * 65)
    split_desc = f"imb{a.imb_ratio}" if a.imb_ratio is not None else (
        "fixed LT (BaCon .txt)" if ds in FIXED_LT_DATASETS else "balanced SSB")
    print(f"Kernel   : {user}/{slug}\nRun      : {run_name}\nDataset  : {ds} ({split_desc})\n"
          f"Config   : {a.config} {CONFIG_MAPPING[a.config]}\n"
          f"Recipe   : {a.recipe} {RECIPES[a.recipe]}\nSources  : {sources}\nStaging  : {staging}")
    print("=" * 65)
    if a.dry_run:
        print("[DRY RUN] kernel built, not pushed.")
        return

    push = ["kaggle", "kernels", "push", "-p", str(staging)]
    r = subprocess.run(push, capture_output=True, text=True)
    out = (r.stdout or "") + (r.stderr or "")
    print(out.strip())
    if r.returncode != 0 and ("409" in out or "already in use" in out.lower()):
        suffix = str(int(time.time()))[-4:]
        meta["id"] = f"{user}/{slug}-{suffix}"
        meta["title"] = f"{run_name[:44]} {suffix}"
        (staging / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        r = subprocess.run(push, capture_output=True, text=True)
        out = (r.stdout or "") + (r.stderr or "")
        print(out.strip())
    if r.returncode == 0 and "kernel push error" not in out.lower():
        print(f"\nPUSHED. Status : kaggle kernels status {meta['id']}\n"
              f"        Output : kaggle kernels output {meta['id']} -p ./kaggle_out/{run_name}")
    else:
        print("\nPUSH FAILED — see the message above (credentials, GPU quota, slug).")
        sys.exit(1)


if __name__ == "__main__":
    main()
