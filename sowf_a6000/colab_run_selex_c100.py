"""CU-Optimized Colab GPU Runner: Cross-Host Alo_SelEx (ECCV 2024) on CIFAR-100-LT IR=50 (3 Arms, 100 ep).

Uses NVIDIA L4 (~2.7x faster than T4 -> lower total CU per run + 24 GB VRAM), downloads each arm's
artifacts immediately upon completion, and ALWAYS releases the VM via `colab stop` in a finally block.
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
LOCAL_OUT = Path(r"D:\gcd-hosts\research_redesign\evidence\colab_selex_c100")
STATE_CFG = Path(r"C:\Users\tam\.gemini\antigravity\brain\913e2f3d-e6e3-4cd2-8c80-416d114fa098\scratch\colab_selex_state.json")

CODE_FILES = ["model.py", "backbone_adapter.py", "config.py"]
CODE_DIRS = ["data", "util", "sowf_a6000"]

ARMS = [
    (
        "selex_c100_ir50_s0_100ep_plain",
        ["--dataset", "cifar100", "--imb_ratio", "50", "--seed", "0", "--epochs", "100",
         "--batch_size", "128", "--num_workers", "4", "--srd_weight", "0.0", "--eval_epochs", "30,60,100"],
    ),
    (
        "selex_c100_ir50_s0_100ep_swgcd_t0w",
        ["--dataset", "cifar100", "--imb_ratio", "50", "--seed", "0", "--epochs", "100",
         "--batch_size", "128", "--num_workers", "4", "--srd_weight", "2.0",
         "--sowf_mode", "wiener", "--sowf_refresh", "0", "--anchor_alpha", "1.00",
         "--adaptive_srd", "--eval_epochs", "30,60,100"],
    ),
    (
        "selex_c100_ir50_s0_100ep_noplda_t0",
        ["--dataset", "cifar100", "--imb_ratio", "50", "--seed", "0", "--epochs", "100",
         "--batch_size", "128", "--num_workers", "4", "--srd_weight", "2.0",
         "--sowf_mode", "raw", "--sowf_refresh", "0", "--anchor_alpha", "1.00",
         "--adaptive_srd", "--auto_match_tau", "--eval_epochs", "30,60,100"],
    ),
]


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
                    if f.endswith((".pyc", ".sh")) or f in ("modal_sowf_t4.py", "kaggle_push_sowf.py", "colab_run_selex_c100.py"):
                        continue
                    p = Path(root) / f
                    add(p, p.relative_to(REPO).as_posix())
        sp = REPO / "data_uq_idxs_bacon" / "cifar100_k80_imb50"
        for p in sorted(sp.iterdir()):
            if p.is_file():
                add(p, p.relative_to(REPO).as_posix())
    print(f"[bundle] packed {n} files -> {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)", flush=True)


def run_colab(args: list[str], check: bool = True) -> subprocess.CompletedProcess:
    cmd = ["colab", "--config", str(STATE_CFG)] + args
    print(f"[colab] $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, check=check)


def exec_remote(session: str, py_code: str, check: bool = True) -> subprocess.CompletedProcess:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(py_code)
        tmp_path = tf.name
    try:
        return run_colab(["exec", "-s", session, "--timeout", "0", "-f", tmp_path], check=check)
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=str, default="L4", choices=["T4", "L4", "A100"])
    ap.add_argument("--session", type=str, default="sowf-selex-l4")
    ap.add_argument("--dry_run", action="store_true", default=False)
    a = ap.parse_args()

    LOCAL_OUT.mkdir(parents=True, exist_ok=True)
    STATE_CFG.parent.mkdir(parents=True, exist_ok=True)
    zip_path = STATE_CFG.parent / "sowf_selex_bundle.zip"
    build_zip(zip_path)

    if a.dry_run:
        print("[DRY RUN] bundle validated cleanly. Ready to run on Colab", a.gpu)
        return

    t_all = time.time()
    provisioned = False
    try:
        run_colab(["new", "-s", a.session, "--gpu", a.gpu])
        provisioned = True
        run_colab(["usage"], check=False)

        run_colab(["upload", "-s", a.session, str(zip_path), "/content/sowf_bundle.zip"])

        setup_py = r'''
import os, subprocess, zipfile, torch
print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", flush=True)
os.makedirs("/content/sowf_work", exist_ok=True)
with zipfile.ZipFile("/content/sowf_bundle.zip") as z:
    z.extractall("/content/sowf_work")
os.makedirs("/content/data/cifar100", exist_ok=True)
os.makedirs("/content/sowf_out", exist_ok=True)
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=False)
'''
        exec_remote(a.session, setup_py)

        for run_name, flags in ARMS:
            local_run_dir = LOCAL_OUT / run_name
            if (local_run_dir / "summary.json").is_file():
                print(f"[LOCAL SKIP] {run_name} already downloaded.", flush=True)
                continue
            local_run_dir.mkdir(parents=True, exist_ok=True)

            t_arm = time.time()
            print(f"\n================ LAUNCHING ARM: {run_name} ================", flush=True)
            arm_py = f'''
import os, subprocess, sys
os.chdir("/content/sowf_work")
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env["SIMGCD_CIFAR100_ROOT"] = "/content/data/cifar100"
env["OMP_NUM_THREADS"] = "4"
env["MKL_NUM_THREADS"] = "4"
cmd = [sys.executable, "-u", "sowf_a6000/train_selex_killtest.py", "--run_name", {run_name!r}, "--out_root", "/content/sowf_out"] + {flags!r}
print("[RUN]", " ".join(cmd), flush=True)
rc = subprocess.run(cmd, env=env).returncode
if rc != 0:
    sys.exit(rc)
subprocess.run([sys.executable, "-u", "sowf_a6000/eval_full_mmf.py", "--out_root", "/content/sowf_out", "--filter", {run_name!r}, "--include_du"], env=env, check=False)
'''
            exec_remote(a.session, arm_py)

            # Immediately download completed artifacts before starting next arm (crash-safe)
            for fn in ("summary.json", "epoch_curve.csv", "final_features.npz"):
                run_colab(["download", "-s", a.session, f"/content/sowf_out/{run_name}/{fn}", str(local_run_dir / fn)], check=False)
            run_colab(["download", "-s", a.session, "/content/sowf_out/full_mmf_table.csv", str(LOCAL_OUT / f"mmf_{run_name}.csv")], check=False)
            print(f"[SAVED LOCAL] {run_name} in {(time.time() - t_arm) / 60.0:.1f} min -> {local_run_dir}", flush=True)

        # Final combined full_mmf_table across all 3 arms
        final_eval_py = r'''
import os, subprocess, sys
os.chdir("/content/sowf_work")
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
subprocess.run([sys.executable, "-u", "sowf_a6000/eval_full_mmf.py", "--out_root", "/content/sowf_out", "--include_du"], env=env, check=False)
'''
        exec_remote(a.session, final_eval_py, check=False)
        run_colab(["download", "-s", a.session, "/content/sowf_out/full_mmf_table.csv", str(LOCAL_OUT / "full_mmf_table_all3.csv")], check=False)
        print(f"\n[ALL 3 ARMS DONE] total wall time = {(time.time() - t_all) / 60.0:.1f} min", flush=True)
    finally:
        if provisioned:
            print(f"[CLEANUP] Stopping Colab VM session '{a.session}' to protect Compute Units...", flush=True)
            run_colab(["stop", "-s", a.session], check=False)
            run_colab(["usage"], check=False)


if __name__ == "__main__":
    main()
