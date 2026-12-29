"""Parallel Modal T4 Launcher for SOWF / PLDA + Held-Out D_L^val 200-ep Suite.

Runs 9 non-overlapping 200-ep jobs in parallel on Modal T4 GPUs (reusing `bacon-storage` volume):
  - CUB-200 IR=10 (4 arms): Plain, SW-GCD, NO-PLDA SelfRef_Raw (auto_match_tau), SW-GCD + Held-Out D_L^val 20%
  - Cars-196 IR=10 (1 arm): SW-GCD + Held-Out D_L^val 20% (pairs 1:1 with A6000 GPU 2 full-D_L runs)
  - CIFAR-100-LT IR=100 (4 arms): Plain, SW-GCD, NO-PLDA SelfRef_Raw (auto_match_tau), SW-GCD + Held-Out D_L^val 20%

Usage (from repo root):
  # Launch entire wave detached in parallel on Modal T4:
  modal run --detach sowf_a6000/modal_sowf_t4.py::launch_wave

  # Inspect live/completed summary tables anytime:
  modal run sowf_a6000/modal_sowf_t4.py::summarize
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Dict, List

import modal

APP_NAME = "sowf-modal-t4-wave1"
REPO_ROOT = Path(__file__).resolve().parents[1]
REMOTE_REPO = "/root/simgcd"
STORAGE_DIR = "/bacon-storage"
DATA_DIR = f"{STORAGE_DIR}/data"
OUT_ROOT = f"{STORAGE_DIR}/outputs/sowf_modal_v1"
TORCH_CACHE_DIR = f"{STORAGE_DIR}/torch-cache"

app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install(
        "loguru",
        "numpy<2",
        "pandas",
        "scikit-learn",
        "scipy",
        "tqdm",
        "pillow",
        "torch",
        "torchvision",
    )
    .add_local_dir(
        str(REPO_ROOT),
        remote_path=REMOTE_REPO,
        ignore=["dev_outputs", "__pycache__", ".git", "venv", ".venv", "outputs", "kaggle_out", "claude", "log"],
    )
)

storage_volume = modal.Volume.from_name("bacon-storage", create_if_missing=True)


def _base_env() -> Dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    env["TORCH_HOME"] = TORCH_CACHE_DIR
    env["SIMGCD_DINO_REPO"] = f"{TORCH_CACHE_DIR}/hub/facebookresearch_dinov2_main"
    env["SIMGCD_DINO_WEIGHTS"] = f"{TORCH_CACHE_DIR}/hub/checkpoints/dinov2_vitb14_pretrain.pth"
    env["SIMGCD_CUB_ROOT"] = f"{DATA_DIR}/cub"
    env["SIMGCD_SCARS_ROOT"] = f"{DATA_DIR}/cars"
    env["SIMGCD_CIFAR100_ROOT"] = f"{DATA_DIR}/cifar100"
    env["SIMGCD_AIRCRAFT_ROOT"] = f"{DATA_DIR}/aircraft/fgvc-aircraft-2013b"
    env["SIMGCD_IMAGENET_ROOT"] = f"{DATA_DIR}/imagenet"
    return env


@app.function(
    image=image,
    volumes={STORAGE_DIR: storage_volume},
    cpu=2.0,
    memory=8192,
    timeout=900,
)
def prep_cache_and_cifar100() -> str:
    """Download CIFAR-100 and DINOv2 ViT-B/14 hub cache once onto shared volume to prevent parallel write races."""
    import torch
    from torchvision.datasets import CIFAR100

    os.makedirs(f"{DATA_DIR}/cifar100", exist_ok=True)
    os.makedirs(TORCH_CACHE_DIR, exist_ok=True)
    os.makedirs(OUT_ROOT, exist_ok=True)
    os.environ["TORCH_HOME"] = TORCH_CACHE_DIR

    print("[PREP] Ensuring CIFAR-100 on volume...", flush=True)
    CIFAR100(root=f"{DATA_DIR}/cifar100", train=True, download=True)
    CIFAR100(root=f"{DATA_DIR}/cifar100", train=False, download=True)

    print("[PREP] Ensuring DINOv2 ViT-B/14 weights in TORCH_HOME...", flush=True)
    torch.hub.set_dir(f"{TORCH_CACHE_DIR}/hub")
    torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", pretrained=True, trust_repo=True)
    storage_volume.commit()
    print(f"[PREP] hub files={os.listdir(f'{TORCH_CACHE_DIR}/hub')}", flush=True)
    print("[PREP] Done and committed to bacon-storage.", flush=True)
    return "OK"


@app.function(
    image=image,
    gpu="T4",
    volumes={STORAGE_DIR: storage_volume},
    cpu=4.0,
    memory=16384,
    timeout=4 * 3600,
)
def run_job(job: Dict) -> str:
    """Execute one training run via sowf_a6000/train_simgcd_killtest.py and commit volume outputs."""
    storage_volume.reload()
    os.makedirs(OUT_ROOT, exist_ok=True)
    env = _base_env()
    cmd: List[str] = [
        "python", "-u", "sowf_a6000/train_simgcd_killtest.py",
        "--run_name", str(job["run_name"]),
        "--dataset", str(job["dataset"]),
        "--imb_ratio", str(job["imb_ratio"]),
        "--seed", str(job.get("seed", 0)),
        "--epochs", str(job.get("epochs", 200)),
        "--num_workers", "4",
        "--srd_weight", str(job.get("srd_weight", 0.0)),
        "--sowf_mode", str(job.get("sowf_mode", "dual_pow")),
        "--sowf_beta", str(job.get("sowf_beta", 0.20)),
        "--sowf_refresh", str(job.get("sowf_refresh", 10)),
        "--anchor_alpha", str(job.get("anchor_alpha", 0.35)),
        "--srd_tau_s", str(job.get("srd_tau_s", 0.15)),
        "--srd_tau_t", str(job.get("srd_tau_t", 0.10)),
        "--val_frac", str(job.get("val_frac", 0.0)),
        "--eval_epochs", str(job.get("eval_epochs", "30,60,100,200")),
        "--out_root", OUT_ROOT,
    ]
    if job.get("adaptive_srd", False):
        cmd.append("--adaptive_srd")
    if job.get("auto_match_tau", False):
        cmd.append("--auto_match_tau")

    print(f"[MODAL T4] Starting {job['run_name']}:\n  " + " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd=REMOTE_REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        if "[MILESTONE" in line or "[DONE]" in line:
            try:
                storage_volume.commit()
            except Exception as exc:
                print(f"[WARN] Interim commit skipped: {exc}", flush=True)
    rc = proc.wait()
    storage_volume.commit()
    if rc != 0:
        raise RuntimeError(f"Job {job['run_name']} failed with exit code {rc}")
    return f"DONE: {job['run_name']}"


@app.function(
    image=image,
    volumes={STORAGE_DIR: storage_volume},
    cpu=2.0,
    memory=4096,
    timeout=300,
)
def print_summary() -> str:
    storage_volume.reload()
    res = subprocess.run(
        ["python", "-u", "sowf_a6000/summarize_a6000.py", "--out_root", OUT_ROOT],
        cwd=REMOTE_REPO,
        capture_output=True,
        text=True,
    )
    out = res.stdout + ("\n" + res.stderr if res.stderr else "")
    print(out, flush=True)
    return out


WAVE1_JOBS: List[Dict] = [
    # 1-4: CUB-200 IR=10 (200 ep, 4 arms including Online Held-Out D_L^val 20%)
    dict(run_name="cub_s0_200ep_plain", dataset="cub", imb_ratio=10, seed=0, epochs=200, srd_weight=0.0),
    dict(run_name="cub_s0_200ep_swgcd", dataset="cub", imb_ratio=10, seed=0, epochs=200, srd_weight=2.0, sowf_mode="dual_pow", anchor_alpha=0.35, adaptive_srd=True),
    dict(run_name="cub_s0_200ep_selfref_raw", dataset="cub", imb_ratio=10, seed=0, epochs=200, srd_weight=2.0, sowf_mode="raw", anchor_alpha=0.35, adaptive_srd=True, auto_match_tau=True),
    dict(run_name="cub_s0_200ep_swgcd_val20", dataset="cub", imb_ratio=10, seed=0, epochs=200, srd_weight=2.0, sowf_mode="dual_pow", anchor_alpha=0.35, adaptive_srd=True, val_frac=0.20),
    # 5: Cars-196 IR=10 (Online Held-Out D_L^val 20%, pairs 1:1 with A6000 GPU 2 full-D_L runs)
    dict(run_name="cars_s0_200ep_swgcd_val20", dataset="scars", imb_ratio=10, seed=0, epochs=200, srd_weight=2.0, sowf_mode="dual_pow", anchor_alpha=0.35, adaptive_srd=True, val_frac=0.20),
    # 6-9: CIFAR-100-LT IR=100 (BaCon split, 200 ep, 4 arms)
    dict(run_name="cifar100_ir100_s0_200ep_plain", dataset="cifar100", imb_ratio=100, seed=0, epochs=200, srd_weight=0.0),
    dict(run_name="cifar100_ir100_s0_200ep_swgcd", dataset="cifar100", imb_ratio=100, seed=0, epochs=200, srd_weight=2.0, sowf_mode="dual_pow", anchor_alpha=0.35, adaptive_srd=True),
    dict(run_name="cifar100_ir100_s0_200ep_selfref_raw", dataset="cifar100", imb_ratio=100, seed=0, epochs=200, srd_weight=2.0, sowf_mode="raw", anchor_alpha=0.35, adaptive_srd=True, auto_match_tau=True),
    dict(run_name="cifar100_ir100_s0_200ep_swgcd_val20", dataset="cifar100", imb_ratio=100, seed=0, epochs=200, srd_weight=2.0, sowf_mode="dual_pow", anchor_alpha=0.35, adaptive_srd=True, val_frac=0.20),
]


@app.local_entrypoint()
def launch_wave() -> None:
    print(f"[LAUNCH] Preparing shared CIFAR-100 & DINOv2 cache on bacon-storage...", flush=True)
    prep_cache_and_cifar100.remote()
    print(f"[LAUNCH] Spawning {len(WAVE1_JOBS)} parallel Modal T4 jobs...", flush=True)
    handles = []
    for j in WAVE1_JOBS:
        h = run_job.spawn(j)
        handles.append((j["run_name"], h))
        print(f"  [SPAWNED] {j['run_name']} -> call_id={h.object_id}", flush=True)
    print(f"\nAll {len(handles)} T4 jobs spawned! Waiting for completion (safe to detach if run with --detach)...", flush=True)
    for name, h in handles:
        res = h.get()
        print(f"  [FINISHED] {name}: {res}", flush=True)
    print("\n=== ALL MODAL T4 JOBS COMPLETE — FINAL SUMMARY ===", flush=True)
    print_summary.remote()


@app.local_entrypoint()
def summarize() -> None:
    print_summary.remote()
