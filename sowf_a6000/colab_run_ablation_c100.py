"""Parallel 3-Worker Colab T4 Runner: IJCAI Ablation & Sensitivity Suite on CIFAR-100-LT IR=50 (100 ep).

Splits 7 controlled SimGCD ablation runs across 3 independent Colab T4 sessions (same total CU ~8-9 CU,
3x faster wall time ~1.5-2.5 hr!), streams live epoch stdout, downloads each run immediately upon completion
to D:\\gcd-hosts\\research_redesign\\evidence\\colab_ablation_c100\\, and ALWAYS runs `colab stop` in finally.

  Worker 1 (Weight w0):      w0 in {0.5, 1.0, 4.0}     (paired with existing w0=0.0 Plain & w0=2.0 SW-GCD)
  Worker 2 (Temp tau_t):     tau_t in {0.05, 0.20}     (paired with existing tau_t=0.10)
  Worker 3 (Refresh/Anchor): (R=10, a=0.5), (R=10, a=0.0) (paired with existing R=0, a=1.0)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parents[1]
LOCAL_OUT = Path(r"D:\gcd-hosts\research_redesign\evidence\colab_ablation_c100")
SCRATCH = Path(r"C:\Users\tam\.gemini\antigravity\brain\913e2f3d-e6e3-4cd2-8c80-416d114fa098\scratch")

CODE_FILES = ["model.py", "backbone_adapter.py", "config.py"]
CODE_DIRS = ["data", "util", "sowf_a6000"]

BASE = [
    "--dataset", "cifar100", "--imb_ratio", "50", "--seed", "0", "--epochs", "100",
    "--batch_size", "128", "--num_workers", "4", "--sowf_mode", "wiener",
    "--adaptive_srd", "--eval_epochs", "30,60,100",
]

WORKERS = {
    1: [
        ("abl_c100_ir50_w05", BASE + ["--srd_weight", "0.5", "--sowf_refresh", "0", "--anchor_alpha", "1.00", "--srd_tau_t", "0.10"]),
        ("abl_c100_ir50_w10", BASE + ["--srd_weight", "1.0", "--sowf_refresh", "0", "--anchor_alpha", "1.00", "--srd_tau_t", "0.10"]),
        ("abl_c100_ir50_w40", BASE + ["--srd_weight", "4.0", "--sowf_refresh", "0", "--anchor_alpha", "1.00", "--srd_tau_t", "0.10"]),
    ],
    2: [
        ("abl_c100_ir50_tau005", BASE + ["--srd_weight", "2.0", "--sowf_refresh", "0", "--anchor_alpha", "1.00", "--srd_tau_t", "0.05"]),
        ("abl_c100_ir50_tau020", BASE + ["--srd_weight", "2.0", "--sowf_refresh", "0", "--anchor_alpha", "1.00", "--srd_tau_t", "0.20"]),
    ],
    3: [
        ("abl_c100_ir50_r10_a05", BASE + ["--srd_weight", "2.0", "--sowf_refresh", "10", "--anchor_alpha", "0.50", "--srd_tau_t", "0.10"]),
        ("abl_c100_ir50_r10_a00", BASE + ["--srd_weight", "2.0", "--sowf_refresh", "10", "--anchor_alpha", "0.00", "--srd_tau_t", "0.10"]),
    ],
}


def build_zip(zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        def add(p: Path, arc: str) -> None:
            nonlocal n
            data = p.read_bytes()
            if p.suffix == ".py":
                compile(data, str(p), "exec")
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
                    if f.endswith((".pyc", ".sh")) or f.startswith(("modal_", "kaggle_push", "colab_run_")):
                        continue
                    p = Path(root) / f
                    add(p, p.relative_to(REPO).as_posix())
        sp = REPO / "data_uq_idxs_bacon" / "cifar100_k80_imb50"
        for p in sorted(sp.iterdir()):
            if p.is_file():
                add(p, p.relative_to(REPO).as_posix())
    print(f"[bundle] packed {n} files -> {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)", flush=True)


def run_colab(cfg: Path, args: list[str], check: bool = True) -> subprocess.CompletedProcess:
    cmd = ["colab", "--config", str(cfg)] + args
    print(f"[colab] $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, check=check)


def exec_remote(cfg: Path, session: str, py_code: str, check: bool = True) -> subprocess.CompletedProcess:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(py_code)
        tmp_path = tf.name
    try:
        return run_colab(cfg, ["exec", "-s", session, "--timeout", "0", "-f", tmp_path], check=check)
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--gpu", type=str, default="T4", choices=["T4", "L4", "A100"])
    ap.add_argument("--dry_run", action="store_true", default=False)
    a = ap.parse_args()

    LOCAL_OUT.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    session = f"sowf-abl-w{a.worker}"
    cfg = SCRATCH / f"colab_ablate_w{a.worker}.json"
    zip_path = SCRATCH / f"sowf_abl_w{a.worker}.zip"
    build_zip(zip_path)
    arms = WORKERS[a.worker]

    if a.dry_run:
        print(f"[DRY RUN] Worker {a.worker} ({session}, GPU={a.gpu}) -> {[r for r, _ in arms]}")
        return

    t_all = time.time()
    provisioned = False
    try:
        run_colab(cfg, ["new", "-s", session, "--gpu", a.gpu])
        provisioned = True
        run_colab(cfg, ["usage"], check=False)
        run_colab(cfg, ["upload", "-s", session, str(zip_path), "/content/sowf_bundle.zip"])

        setup_py = r'''
import os, zipfile, torch
print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", flush=True)
os.makedirs("/content/sowf_work", exist_ok=True)
with zipfile.ZipFile("/content/sowf_bundle.zip") as z:
    z.extractall("/content/sowf_work")
os.makedirs("/content/data/cifar100", exist_ok=True)
os.makedirs("/content/sowf_out", exist_ok=True)
'''
        exec_remote(cfg, session, setup_py)

        for run_name, flags in arms:
            local_run_dir = LOCAL_OUT / run_name
            if (local_run_dir / "summary.json").is_file():
                print(f"[LOCAL SKIP] {run_name} already downloaded.", flush=True)
                continue
            local_run_dir.mkdir(parents=True, exist_ok=True)

            t_arm = time.time()
            print(f"\n================ [W{a.worker}] LAUNCHING: {run_name} ================", flush=True)
            arm_py = f'''
import os, subprocess, sys
os.chdir("/content/sowf_work")
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env["SIMGCD_CIFAR100_ROOT"] = "/content/data/cifar100"
env["OMP_NUM_THREADS"] = "4"
env["MKL_NUM_THREADS"] = "4"
cmd = [sys.executable, "-u", "sowf_a6000/train_simgcd_killtest.py", "--run_name", {run_name!r}, "--out_root", "/content/sowf_out"] + {flags!r}
print("[RUN]", " ".join(cmd), flush=True)
p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(line, end="", flush=True)
rc = p.wait()
if rc != 0:
    sys.exit(rc)
p2 = subprocess.Popen(
    [sys.executable, "-u", "sowf_a6000/eval_full_mmf.py", "--out_root", "/content/sowf_out", "--filter", {run_name!r}, "--include_du"],
    env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
)
for line in p2.stdout:
    print(line, end="", flush=True)
p2.wait()
'''
            exec_remote(cfg, session, arm_py)

            for fn in ("summary.json", "epoch_curve.csv", "final_features.npz"):
                run_colab(cfg, ["download", "-s", session, f"/content/sowf_out/{run_name}/{fn}", str(local_run_dir / fn)], check=False)
            run_colab(cfg, ["download", "-s", session, "/content/sowf_out/full_mmf_table.csv", str(LOCAL_OUT / f"mmf_{run_name}.csv")], check=False)
            print(f"[SAVED LOCAL] {run_name} in {(time.time() - t_arm) / 60.0:.1f} min -> {local_run_dir}", flush=True)

        print(f"\n[WORKER {a.worker} ALL DONE] wall time = {(time.time() - t_all) / 60.0:.1f} min", flush=True)
    finally:
        if provisioned:
            print(f"[CLEANUP] Stopping Colab VM '{session}' to protect Compute Units...", flush=True)
            run_colab(cfg, ["stop", "-s", session], check=False)
            run_colab(cfg, ["usage"], check=False)


if __name__ == "__main__":
    main()
