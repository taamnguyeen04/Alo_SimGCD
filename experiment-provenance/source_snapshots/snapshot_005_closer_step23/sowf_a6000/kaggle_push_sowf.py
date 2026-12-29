"""Push SOWF / SW-GCD (SimGCD or BaCon host) jobs to Kaggle GPU (Save & Run All).

Packs repo code + sowf_a6000/ + required split files into a self-contained base64 zip inside run_script.py,
auto-detects the currently active Kaggle account username (works with ~/.kaggle/access_token AND kaggle.json),
auto-attaches the right dataset slugs (parkjohnychae/herbarium-2019, minhtmnguyntrn/imagenet100-cmc,
nguyntrnminhtm/gcd-data), validates locally with --dry_run, and pushes via `kaggle kernels push`.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from kaggle_run_simgcd import IMB_SPLIT_DIR, map_dataset_name, resolve_imb_split_dir  # noqa: E402

CODE_FILES = ["kaggle_run_simgcd.py", "model.py", "backbone_adapter.py", "config.py"]
CODE_DIRS = ["data", "util", "sowf_a6000"]


def detect_kaggle_username() -> str:
    # 0. Fast official kaggle API (works with BOTH ~/.kaggle/access_token and kaggle.json, even on fresh accounts!)
    try:
        import kaggle  # noqa: F401
        u = kaggle.api.get_config_value("username")
        if u:
            return str(u).strip()
    except Exception:
        pass
    # 1. Fallback to active kaggle CLI
    for sub in (["kaggle", "kernels", "list", "--mine", "--page-size", "1"], ["kaggle", "datasets", "list", "--mine", "--page-size", "1"]):
        try:
            r = subprocess.run(sub, capture_output=True, text=True, timeout=20)
            for line in (r.stdout or "").splitlines():
                m = re.match(r"^([A-Za-z0-9_-]+)/\S+", line.strip())
                if m:
                    return m.group(1)
        except Exception:
            pass
    # 2. Fallback to ~/.kaggle/kaggle.json or env
    kj = Path.home() / ".kaggle" / "kaggle.json"
    if kj.is_file():
        try:
            return str(json.loads(kj.read_text(encoding="utf-8"))["username"])
        except Exception:
            pass
    for k in ("KAGGLE_USERNAME", "KAGGLE_USER_NAME", "KAGGLE_USER"):
        if os.environ.get(k):
            return os.environ[k]
    raise RuntimeError("Could not detect Kaggle username; pass --kaggle_user <username>")


def build_bundle_b64(dataset: str, imb_ratio: int | None) -> str:
    buf = io.BytesIO()
    n = 0
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        def add(path: Path, arc: str) -> None:
            nonlocal n
            data = path.read_bytes()
            if path.suffix == ".py":
                compile(data, str(path), "exec")
            z.writestr(arc, data)
            n += 1

        for f in CODE_FILES:
            p = REPO / f
            if p.is_file():
                add(p, f)
        for d in CODE_DIRS:
            for root, dirs, files in os.walk(REPO / d):
                dirs[:] = [x for x in dirs if x != "__pycache__"]
                for f in sorted(files):
                    if f.endswith((".pyc", ".sh")) or f in ("modal_sowf_t4.py", "kaggle_push_sowf.py"):
                        continue
                    p = Path(root) / f
                    add(p, p.relative_to(REPO).as_posix())

        if dataset == "cifar100":
            ir = int(imb_ratio or 100)
            sp = REPO / "data_uq_idxs_bacon" / f"cifar100_k80_imb{ir}"
            for p in sorted(sp.iterdir()):
                if p.is_file():
                    add(p, p.relative_to(REPO).as_posix())
        elif imb_ratio is not None and dataset in IMB_SPLIT_DIR:
            sp = resolve_imb_split_dir(REPO, dataset, imb_ratio)
            for p in sorted(sp.iterdir()):
                if p.is_file():
                    add(p, p.relative_to(REPO).as_posix())
        elif dataset == "imagenet_100":
            sp = REPO / "splits" / "imagenet100"
            if sp.is_dir():
                for p in sorted(sp.iterdir()):
                    if p.is_file():
                        add(p, p.relative_to(REPO).as_posix())

    raw = buf.getvalue()
    print(f"[bundle] {n} files, {len(raw) / 1024:.1f} KB zipped", flush=True)
    return base64.b64encode(raw).decode("ascii")


def main() -> None:
    ap = argparse.ArgumentParser("Push SOWF / SW-GCD job to Kaggle GPU")
    ap.add_argument("--host", choices=["simgcd", "bacon", "selex"], default="simgcd")
    ap.add_argument("--run_name", type=str, required=True)
    ap.add_argument("--dataset", type=str, required=True)
    ap.add_argument("--imb_ratio", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--srd_weight", type=float, default=0.0)
    ap.add_argument("--sowf_mode", type=str, default="dual_pow", choices=["raw", "wiener", "dual_pow", "eb_sat"])
    ap.add_argument("--sowf_beta", type=float, default=0.20)
    ap.add_argument("--sowf_refresh", type=int, default=10)
    ap.add_argument("--anchor_alpha", type=float, default=0.35)
    ap.add_argument("--srd_tau_s", type=float, default=0.15)
    ap.add_argument("--srd_tau_t", type=float, default=0.10)
    ap.add_argument("--adaptive_srd", action="store_true", default=False)
    ap.add_argument("--auto_match_tau", action="store_true", default=False)
    ap.add_argument("--eval_epochs", type=str, default="30,60,100,200")
    ap.add_argument("--kaggle_user", type=str, default=None)
    ap.add_argument("--dataset_slug", type=str, default="nguyntrnminhtm/gcd-data")
    ap.add_argument("--dry_run", action="store_true", default=False)
    a, extra_args = ap.parse_known_args()

    ds = map_dataset_name(a.dataset)
    user = a.kaggle_user or detect_kaggle_username()
    slug = f"sowf-{a.run_name}".lower().replace("_", "-")[:50].strip("-")

    runner_args = [
        "sowf_a6000/kaggle_run_sowf.py",
        "--host", a.host,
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
    ]
    if a.imb_ratio is not None:
        runner_args += ["--imb_ratio", str(a.imb_ratio)]
    if a.adaptive_srd:
        runner_args.append("--adaptive_srd")
    if a.auto_match_tau:
        runner_args.append("--auto_match_tau")
    if extra_args:
        runner_args.extend(extra_args)

    # Local dry-run validation before pushing
    v = subprocess.run([sys.executable, str(REPO / runner_args[0]), *runner_args[1:], "--dry_run"], cwd=str(REPO), capture_output=True, text=True)
    if v.returncode != 0:
        print("[ERROR] dry-run failed:\n", v.stdout, v.stderr, flush=True)
        sys.exit(1)

    staging = REPO / "build_kaggle_sowf" / slug
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    b64 = build_bundle_b64(ds, a.imb_ratio)
    if len(b64) > 900_000:
        print(f"[WARN] bundle size {len(b64)} chars is close to Kaggle limit!", flush=True)

    script = f'''# Self-contained SOWF / SW-GCD Kaggle GPU runner ({a.run_name})
import base64, io, os, subprocess, sys, zipfile
BUNDLE_B64 = """{b64}"""
target = "/kaggle/working/sowf_bundle"
os.makedirs(target, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE_B64.encode("ascii")))) as z:
    z.extractall(target)
os.chdir(target)
cmd = [sys.executable] + {json.dumps(runner_args)}
print("[Kaggle Bootstrap] launching:", " ".join(cmd), flush=True)
sys.exit(subprocess.run(cmd).returncode)
'''
    (staging / "run_script.py").write_text(script, encoding="utf-8")

    sources = []
    if ds == "herbarium_19":
        sources.append("parkjohnychae/herbarium-2019")
    elif ds == "imagenet_100":
        sources.append("minhtmnguyntrn/imagenet100-cmc")
    else:
        if a.dataset_slug:
            sources.append(a.dataset_slug)

    meta = {
        "id": f"{user}/{slug}",
        "title": f"sowf {a.run_name}"[:50],
        "code_file": "run_script.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "true",
        "dataset_sources": sources,
        "competition_sources": [],
        "kernel_sources": [],
    }
    (staging / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Kernel : {meta['id']} | Host={a.host} | Dataset={ds} (imb={a.imb_ratio}) | Sources={sources}", flush=True)
    if a.dry_run:
        print("[DRY RUN] built cleanly, not pushed.", flush=True)
        return

    push = subprocess.run(["kaggle", "kernels", "push", "-p", str(staging)], capture_output=True, text=True)
    out = (push.stdout or "") + (push.stderr or "")
    print(out.strip(), flush=True)
    if push.returncode != 0 and ("409" in out or "already in use" in out.lower()):
        suf = str(int(time.time()))[-4:]
        meta["id"] = f"{user}/{slug[:45]}-{suf}"
        meta["title"] = f"sowf {a.run_name}"[:44] + f" {suf}"
        (staging / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        push = subprocess.run(["kaggle", "kernels", "push", "-p", str(staging)], capture_output=True, text=True)
        out = (push.stdout or "") + (push.stderr or "")
        print(out.strip(), flush=True)
    if push.returncode != 0 or "error" in out.lower():
        sys.exit(1)
    print(f"PUSHED OK -> status: kaggle kernels status {meta['id']}", flush=True)


if __name__ == "__main__":
    main()
