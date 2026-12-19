"""Kaggle-side runner for SOWF / PLDA + Cap-Ward (SimGCD & BaCon hosts).

Automatically locates dataset roots under /kaggle/input using SimGCD's tested kaggle_run_simgcd locators,
runs sowf_a6000/train_simgcd_killtest.py (or train_bacon_killtest.py), and finishes by running
sowf_a6000/eval_full_mmf.py so every Kaggle output includes full All/Old/New/Many/Med/Few/kFew/uFew!
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

BUNDLE_ROOT = Path(__file__).resolve().parents[1]
if str(BUNDLE_ROOT) not in sys.path:
    sys.path.insert(0, str(BUNDLE_ROOT))

from kaggle_run_simgcd import (  # noqa: E402
    ENV_VAR,
    FINDERS,
    KAGGLE_INPUT,
    _shallowest,
    find_dino_offline,
    map_dataset_name,
    maybe_extract_archives,
    scan_roots,
)


def main() -> None:
    p = argparse.ArgumentParser("Kaggle runner for SOWF / SW-GCD")
    p.add_argument("--host", choices=["simgcd", "bacon", "selex"], default="simgcd")
    p.add_argument("--run_name", type=str, required=True)
    p.add_argument("--dataset", type=str, required=True)
    p.add_argument("--imb_ratio", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--srd_weight", type=float, default=0.0)
    p.add_argument("--sowf_mode", type=str, default="dual_pow", choices=["raw", "wiener", "dual_pow", "eb_sat"])
    p.add_argument("--sowf_beta", type=float, default=0.20)
    p.add_argument("--sowf_refresh", type=int, default=10)
    p.add_argument("--anchor_alpha", type=float, default=0.35)
    p.add_argument("--srd_tau_s", type=float, default=0.15)
    p.add_argument("--srd_tau_t", type=float, default=0.10)
    p.add_argument("--adaptive_srd", action="store_true", default=False)
    p.add_argument("--auto_match_tau", action="store_true", default=False)
    p.add_argument("--eval_epochs", type=str, default="30,60,100,200")
    p.add_argument("--out_root", type=str, default="/kaggle/working/sowf_out")
    p.add_argument("--dry_run", action="store_true", default=False)
    a, extra_args = p.parse_known_args()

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
            # Fallback: torchvision downloads CIFAR-100 cleanly with Internet ON
            root = Path("/kaggle/working/data/cifar100")
            root.mkdir(parents=True, exist_ok=True)
            print(f"[data-locate] cifar100 fallback auto-download dir={root}", flush=True)
        if root is None:
            print(f"[data-locate] ERROR: cannot find '{ds}' under /kaggle/input. Top dirs:", flush=True)
            for d in _shallowest(dirs)[:100]:
                print("  ", d, flush=True)
            sys.exit(2)
        env[ENV_VAR[ds]] = str(root)
        print(f"[data-locate] {ENV_VAR[ds]}={root}", flush=True)

        repo, weights = find_dino_offline(dirs, files)
        if repo is not None:
            env["SIMGCD_DINO_REPO"] = str(repo)
            print(f"[dino-offline] SIMGCD_DINO_REPO={repo}", flush=True)
            if weights is not None:
                env["SIMGCD_DINO_WEIGHTS"] = str(weights)
                print(f"[dino-offline] SIMGCD_DINO_WEIGHTS={weights}", flush=True)
    else:
        a.out_root = str(BUNDLE_ROOT / "sowf_kaggle_dryrun")

    trainer = {
        "simgcd": "sowf_a6000/train_simgcd_killtest.py",
        "bacon": "sowf_a6000/train_bacon_killtest.py",
        "selex": "sowf_a6000/train_selex_killtest.py",
    }[a.host]
    cmd = [
        sys.executable, "-u", trainer,
        "--run_name", a.run_name,
        "--dataset", ds,
        "--seed", str(a.seed),
        "--epochs", str(a.epochs),
        "--batch_size", str(a.batch_size),
        "--num_workers", str(a.num_workers),
        "--lr", str(a.lr),
        "--srd_weight", str(a.srd_weight),
        "--sowf_mode", a.sowf_mode,
        "--sowf_beta", str(a.sowf_beta),
        "--sowf_refresh", str(a.sowf_refresh),
        "--anchor_alpha", str(a.anchor_alpha),
        "--srd_tau_s", str(a.srd_tau_s),
        "--srd_tau_t", str(a.srd_tau_t),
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

    print("[Kaggle SOWF Runner] cmd:\n  " + " ".join(cmd), flush=True)
    if a.dry_run:
        import py_compile, re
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

    # Auto-run full Many/Med/Few + kFew/uFew table on saved final_features.npz!
    print("\n[Kaggle SOWF Runner] Computing full Many/Med/Few + kFew/uFew table...", flush=True)
    subprocess.run(
        [sys.executable, "-u", "sowf_a6000/eval_full_mmf.py", "--out_root", a.out_root, "--include_du"],
        env=env,
        check=False,
    )
    sm = Path(a.out_root) / a.run_name / "summary.json"
    if sm.is_file():
        print("\n[Kaggle SOWF Runner] summary.json:", flush=True)
        print(json.dumps(json.loads(sm.read_text(encoding="utf-8")), indent=2)[:4000], flush=True)


if __name__ == "__main__":
    main()
