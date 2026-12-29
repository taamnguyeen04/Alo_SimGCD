"""Modal GPU Launcher for SEAL + PLDA + Cap-Ward (CW) + SW-GCD.

Reuses the shared `bacon-storage` Modal Volume (`/bacon-storage/data/...` and `/bacon-storage/torch-cache`)
just like SimGCD and BaCon, and writes outputs to `/bacon-storage/outputs/seal_sowf/`.

Supports BOTH single-job launches AND parallel multi-job waves on T4 / L4 / A10G / A100 GPUs:

  # 0. One-time prep (download CIFAR-100 + DINOv2 ViT-B/14 reg4 weights onto bacon-storage):
  modal run modal_train_seal.py::prep_cache

  # 1. Single job (detached) — e.g. SEAL + SW-GCD on CUB-200 IR=10:
  modal run --detach modal_train_seal.py::launch \
      --run-name seal_cub_ir10_s0_swgcd --dataset cub --imb-ratio 10 \
      --epochs 100 --srd-weight 2.0 --adaptive-srd --gpu T4

  # 2. Single job — SEAL Plain baseline on Stanford Cars IR=10:
  modal run --detach modal_train_seal.py::launch \
      --run-name seal_cars_ir10_s0_plain --dataset scars --imb-ratio 10 \
      --epochs 100 --srd-weight 0.0 --gpu T4

  # 3. Parallel wave (detached) across CUB / Cars / Aircraft / CIFAR-100:
  modal run --detach modal_train_seal.py::launch_wave --gpu T4

  # 4. Print full All/Old/New/Many/Med/Few summary table from volume anytime:
  modal run modal_train_seal.py::summarize
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

import modal

APP_NAME = "seal-sowf-train"
REPO_ROOT = Path(__file__).resolve().parent
REMOTE_REPO = "/root/alo_seal"
STORAGE_DIR = "/bacon-storage"
DATA_DIR = f"{STORAGE_DIR}/data"
OUT_ROOT = f"{STORAGE_DIR}/outputs/seal_sowf"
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
        ignore=[
            "dev_outputs",
            "build_kaggle_seal",
            "seal_kaggle_dryrun",
            "__pycache__",
            ".git",
            "venv",
            ".venv",
            "outputs",
        ],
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
    herb_root = f"{DATA_DIR}/herbarium" if os.path.isdir(f"{DATA_DIR}/herbarium") else f"{DATA_DIR}/herbarium_19"
    env["SEAL_CUB_ROOT"] = f"{DATA_DIR}/cub"
    env["SEAL_SCARS_ROOT"] = f"{DATA_DIR}/cars"
    env["SEAL_CIFAR100_ROOT"] = f"{DATA_DIR}/cifar100"
    env["SEAL_AIRCRAFT_ROOT"] = f"{DATA_DIR}/aircraft/fgvc-aircraft-2013b"
    env["SEAL_IMAGENET_ROOT"] = f"{DATA_DIR}/imagenet"
    env["SEAL_HERBARIUM_ROOT"] = herb_root
    env["SEAL_RP2K_ROOT"] = f"{DATA_DIR}/RP2k"
    # Mirror to SIMGCD_* for full compatibility
    env["SIMGCD_CUB_ROOT"] = env["SEAL_CUB_ROOT"]
    env["SIMGCD_SCARS_ROOT"] = env["SEAL_SCARS_ROOT"]
    env["SIMGCD_CIFAR100_ROOT"] = env["SEAL_CIFAR100_ROOT"]
    env["SIMGCD_AIRCRAFT_ROOT"] = env["SEAL_AIRCRAFT_ROOT"]
    env["SIMGCD_IMAGENET_ROOT"] = env["SEAL_IMAGENET_ROOT"]
    env["SIMGCD_HERBARIUM_ROOT"] = env["SEAL_HERBARIUM_ROOT"]
    env["SIMGCD_RP2K_ROOT"] = env["SEAL_RP2K_ROOT"]
    return env


def _build_train_cmd(job: Dict) -> List[str]:
    cmd: List[str] = [
        "python", "-u", "sowf_a6000/train_seal_sowf.py",
        "--run_name", str(job["run_name"]),
        "--dataset", str(job["dataset"]),
        "--seed", str(job.get("seed", 0)),
        "--epochs", str(job.get("epochs", 100)),
        "--batch_size", str(job.get("batch_size", 128)),
        "--num_workers", str(job.get("num_workers", 4)),
        "--grad_from_block", str(job.get("grad_from_block", 11)),
        "--backbone_lr", str(job.get("backbone_lr", 0.05)),
        "--lr", str(job.get("lr", 0.1)),
        "--model_name", str(job.get("model_name", "vit_dino_v2")),
        "--srd_weight", str(job.get("srd_weight", 0.0)),
        "--sowf_mode", str(job.get("sowf_mode", "dual_pow")),
        "--sowf_beta", str(job.get("sowf_beta", 0.20)),
        "--sowf_refresh", str(job.get("sowf_refresh", 10)),
        "--anchor_alpha", str(job.get("anchor_alpha", 0.35)),
        "--srd_tau_s", str(job.get("srd_tau_s", 0.15)),
        "--srd_tau_t", str(job.get("srd_tau_t", 0.10)),
        "--val_frac", str(job.get("val_frac", 0.0)),
        "--eval_epochs", str(job.get("eval_epochs", "30,60,100,200")),
        "--out_root", str(job.get("out_root", OUT_ROOT)),
    ]
    if job.get("imb_ratio") is not None:
        cmd += ["--imb_ratio", str(int(job["imb_ratio"]))]
    if job.get("adaptive_srd", False):
        cmd.append("--adaptive_srd")
    if job.get("auto_match_tau", False):
        cmd.append("--auto_match_tau")
    if job.get("overwrite", False):
        cmd.append("--overwrite")
    for extra in job.get("extra_args", []) or []:
        cmd.append(str(extra))
    return cmd


def _preflight_validate(job: Dict) -> List[str]:
    """Validate every CLI flag locally against sowf_a6000/train_seal_sowf.py before spending Modal GPU."""
    cmd = _build_train_cmd(job)
    src = (REPO_ROOT / "sowf_a6000" / "train_seal_sowf.py").read_text(encoding="utf-8")
    known = set(re.findall(r'add_argument\(\s*["\'](--[A-Za-z0-9_]+)["\']', src))
    bad = [c for c in cmd[3:] if c.startswith("--") and c not in known]
    if bad:
        raise ValueError(f"Unknown train_seal_sowf.py flags: {bad}")
    return cmd


@app.function(
    image=image,
    volumes={STORAGE_DIR: storage_volume},
    cpu=2.0,
    memory=8192,
    timeout=900,
)
def prep_cache_remote() -> str:
    """Download CIFAR-100 and DINOv2 ViT-B/14 (reg4 & standard) hub cache once onto bacon-storage."""
    import torch
    from torchvision.datasets import CIFAR100

    os.makedirs(f"{DATA_DIR}/cifar100", exist_ok=True)
    os.makedirs(TORCH_CACHE_DIR, exist_ok=True)
    os.makedirs(OUT_ROOT, exist_ok=True)
    os.environ["TORCH_HOME"] = TORCH_CACHE_DIR

    print("[PREP] Ensuring CIFAR-100 on bacon-storage...", flush=True)
    CIFAR100(root=f"{DATA_DIR}/cifar100", train=True, download=True)
    CIFAR100(root=f"{DATA_DIR}/cifar100", train=False, download=True)

    torch.hub.set_dir(f"{TORCH_CACHE_DIR}/hub")
    for model_tag in ("dinov2_vitb14_reg", "dinov2_vitb14"):
        print(f"[PREP] Caching {model_tag} in TORCH_HOME...", flush=True)
        torch.hub.load("facebookresearch/dinov2", model_tag, pretrained=True, trust_repo=True)

    storage_volume.commit()
    print("[PREP] Done and committed to bacon-storage.", flush=True)
    return "OK"


@app.function(
    image=image,
    gpu="T4",
    volumes={STORAGE_DIR: storage_volume},
    cpu=4.0,
    memory=16384,
    timeout=6 * 3600,
)
def run_job(job: Dict) -> str:
    """Execute one SEAL + PLDA/CW/SW-GCD training run and auto-compute full MMF table."""
    storage_volume.reload()
    out_root = str(job.get("out_root", OUT_ROOT))
    os.makedirs(out_root, exist_ok=True)
    env = _base_env()
    cmd = _build_train_cmd(job)

    print(f"[MODAL SEAL] Starting {job['run_name']}:\n  " + " ".join(cmd), flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=REMOTE_REPO,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        if "[EP " in line or "[DONE]" in line:
            try:
                storage_volume.commit()
            except Exception as exc:
                print(f"[WARN] Interim commit skipped: {exc}", flush=True)
    rc = proc.wait()
    if rc != 0:
        storage_volume.commit()
        raise RuntimeError(f"Job {job['run_name']} failed with exit code {rc}")

    # Auto-generate full All/Old/New/Many/Med/Few + kFew/uFew CSV on volume
    subprocess.run(
        ["python", "-u", "sowf_a6000/eval_full_mmf.py", "--out_root", out_root, "--include_du"],
        cwd=REMOTE_REPO,
        env=env,
        check=False,
    )
    storage_volume.commit()
    return f"DONE: {job['run_name']}"


@app.function(
    image=image,
    volumes={STORAGE_DIR: storage_volume},
    cpu=2.0,
    memory=8192,
    timeout=600,
)
def summarize_remote(out_root: str = OUT_ROOT) -> str:
    storage_volume.reload()
    res = subprocess.run(
        ["python", "-u", "sowf_a6000/eval_full_mmf.py", "--out_root", out_root, "--include_du"],
        cwd=REMOTE_REPO,
        capture_output=True,
        text=True,
    )
    out = (res.stdout or "") + ("\n" + res.stderr if res.stderr else "")
    print(out, flush=True)
    return out


DEFAULT_WAVE_JOBS: List[Dict] = [
    # CUB-200 IR=10 (Plain vs SW-GCD)
    dict(run_name="seal_cub_ir10_s0_100ep_plain", dataset="cub", imb_ratio=10, seed=0, epochs=100, srd_weight=0.0),
    dict(run_name="seal_cub_ir10_s0_100ep_swgcd", dataset="cub", imb_ratio=10, seed=0, epochs=100, srd_weight=2.0, sowf_mode="dual_pow", anchor_alpha=0.35, adaptive_srd=True),
    # Stanford Cars IR=10 (Plain vs SW-GCD)
    dict(run_name="seal_cars_ir10_s0_100ep_plain", dataset="scars", imb_ratio=10, seed=0, epochs=100, srd_weight=0.0),
    dict(run_name="seal_cars_ir10_s0_100ep_swgcd", dataset="scars", imb_ratio=10, seed=0, epochs=100, srd_weight=2.0, sowf_mode="dual_pow", anchor_alpha=0.35, adaptive_srd=True),
    # FGVC-Aircraft IR=10 (Plain vs SW-GCD)
    dict(run_name="seal_air_ir10_s0_100ep_plain", dataset="aircraft", imb_ratio=10, seed=0, epochs=100, srd_weight=0.0),
    dict(run_name="seal_air_ir10_s0_100ep_swgcd", dataset="aircraft", imb_ratio=10, seed=0, epochs=100, srd_weight=2.0, sowf_mode="dual_pow", anchor_alpha=0.35, adaptive_srd=True),
    # CIFAR-100-LT IR=100 (Plain vs SW-GCD)
    dict(run_name="seal_c100_ir100_s0_100ep_plain", dataset="cifar100", imb_ratio=100, seed=0, epochs=100, srd_weight=0.0),
    dict(run_name="seal_c100_ir100_s0_100ep_swgcd", dataset="cifar100", imb_ratio=100, seed=0, epochs=100, srd_weight=2.0, sowf_mode="dual_pow", anchor_alpha=0.35, adaptive_srd=True),
]


@app.local_entrypoint()
def prep_cache() -> None:
    prep_cache_remote.remote()


@app.local_entrypoint()
def launch(
    run_name: str,
    dataset: str = "cub",
    imb_ratio: Optional[int] = None,
    seed: int = 0,
    epochs: int = 100,
    batch_size: int = 128,
    grad_from_block: int = 11,
    backbone_lr: float = 0.05,
    lr: float = 0.1,
    model_name: str = "vit_dino_v2",
    srd_weight: float = 0.0,
    sowf_mode: str = "dual_pow",
    sowf_beta: float = 0.20,
    sowf_refresh: int = 10,
    anchor_alpha: float = 0.35,
    srd_tau_s: float = 0.15,
    srd_tau_t: float = 0.10,
    val_frac: float = 0.0,
    adaptive_srd: bool = False,
    auto_match_tau: bool = False,
    eval_epochs: str = "30,60,100,200",
    gpu: str = "T4",
    overwrite: bool = False,
) -> None:
    job = dict(
        run_name=run_name,
        dataset=dataset,
        imb_ratio=imb_ratio,
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
        grad_from_block=grad_from_block,
        backbone_lr=backbone_lr,
        lr=lr,
        model_name=model_name,
        srd_weight=srd_weight,
        sowf_mode=sowf_mode,
        sowf_beta=sowf_beta,
        sowf_refresh=sowf_refresh,
        anchor_alpha=anchor_alpha,
        srd_tau_s=srd_tau_s,
        srd_tau_t=srd_tau_t,
        val_frac=val_frac,
        adaptive_srd=adaptive_srd,
        auto_match_tau=auto_match_tau,
        eval_epochs=eval_epochs,
        overwrite=overwrite,
    )
    _preflight_validate(job)
    print(f"[PREFLIGHT OK] Launching {run_name} on Modal GPU={gpu}...", flush=True)
    fn = run_job.with_options(gpu=gpu)
    res = fn.remote(job)
    print(f"[FINISHED] {res}", flush=True)


@app.local_entrypoint()
def launch_wave(gpu: str = "T4") -> None:
    for j in DEFAULT_WAVE_JOBS:
        _preflight_validate(j)
    print(f"[LAUNCH] Ensuring shared cache on bacon-storage...", flush=True)
    prep_cache_remote.remote()
    fn = run_job.with_options(gpu=gpu)
    print(f"[LAUNCH] Spawning {len(DEFAULT_WAVE_JOBS)} parallel Modal {gpu} SEAL jobs...", flush=True)
    handles = []
    for j in DEFAULT_WAVE_JOBS:
        h = fn.spawn(j)
        handles.append((j["run_name"], h))
        print(f"  [SPAWNED] {j['run_name']} -> call_id={h.object_id}", flush=True)
    for name, h in handles:
        print(f"  [FINISHED] {name}: {h.get()}", flush=True)
    summarize_remote.remote()


@app.local_entrypoint()
def summarize(out_root: str = OUT_ROOT) -> None:
    summarize_remote.remote(out_root)
