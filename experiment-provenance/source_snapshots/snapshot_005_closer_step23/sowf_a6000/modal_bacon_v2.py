"""Parallel Modal L4 Launcher for Official BaCon V2 (NeurIPS 2023 Parity) Cross-Host Re-run.

Re-runs the complete Cross-Host BaCon suite with all 5 verified official BaCon parity fixes
(p=1.1, memax_weight=1.0, cl_warmup=1, known_sampling_power=0.8, separate CE/CL optimizers,
freq_ema=0.5) across 3 zero-overlap packs on existing Modal `bacon-storage` volumes:

  --pack alo123       (10 L4 runs, ~$3.80 / $9.35 left):
      CUB-200 IR=10 s0 (3 arms) + Cars-196 IR=10 s0 (3 arms) + CIFAR-100-LT IR=100 s0 (4 arms incl. BIA)
  --pack wsthreeplh27 (13 L4 runs, ~$7.20 / $29.99 left):
      CIFAR-100-LT IR=50 (s0 noplda/bia/dual + s1 3-arm + s2 3-arm -> completes 3-seed 9/9!)
      + Herbarium-19 (683 classes, 50 ep, s0: Plain / SW-GCD / NO-PLDA / BIA)
  --pack tam08        (17 L4 runs, ~$6.90 / $30.00 left):
      ImageNet-100-LT IR=213 (s0 bia + s1 3-arm + s2 3-arm -> completes 3-seed 9/9 with A6000 s0!)
      + FGVC-Aircraft-100 IR=10 (full 3-seed 9/9 + s0 BIA)

Usage:
  MODAL_PROFILE=alo123       modal run --detach sowf_a6000/modal_bacon_v2.py::launch_pack --pack alo123
  MODAL_PROFILE=wsthreeplh27 modal run --detach sowf_a6000/modal_bacon_v2.py::launch_pack --pack wsthreeplh27
  MODAL_PROFILE=tam08        modal run --detach sowf_a6000/modal_bacon_v2.py::launch_pack --pack tam08
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Dict, List

import modal

APP_NAME = "sowf-bacon-v2-l4"
REPO_ROOT = Path(__file__).resolve().parents[1]
REMOTE_REPO = "/root/simgcd"
STORAGE_DIR = "/bacon-storage"
DATA_DIR = f"{STORAGE_DIR}/data"
OUT_ROOT = f"{STORAGE_DIR}/outputs/bacon_v2_modal"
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
            "dev_outputs", "__pycache__", ".git", "venv", ".venv",
            "outputs", "kaggle_out", "claude", "log", "*.pth", "*.npz",
        ],
    )
)

storage_volume = modal.Volume.from_name("bacon-storage", create_if_missing=True)


def _detect_data_env() -> Dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    env["TORCH_HOME"] = TORCH_CACHE_DIR

    dino_repo = f"{TORCH_CACHE_DIR}/hub/facebookresearch_dinov2_main"
    dino_weights = f"{TORCH_CACHE_DIR}/hub/checkpoints/dinov2_vitb14_pretrain.pth"
    if os.path.isfile(f"{dino_repo}/hubconf.py"):
        env["SIMGCD_DINO_REPO"] = dino_repo
    if os.path.isfile(dino_weights):
        env["SIMGCD_DINO_WEIGHTS"] = dino_weights

    # CUB: expects parent of CUB_200_2011
    env["SIMGCD_CUB_ROOT"] = f"{DATA_DIR}/cub" if os.path.isdir(f"{DATA_DIR}/cub/CUB_200_2011") else DATA_DIR
    # Cars
    env["SIMGCD_SCARS_ROOT"] = f"{DATA_DIR}/cars"
    # CIFAR-100
    env["SIMGCD_CIFAR100_ROOT"] = f"{DATA_DIR}/cifar100"
    # Aircraft (expects root/data/images)
    if os.path.isdir(f"{DATA_DIR}/aircraft/fgvc-aircraft-2013b/data/images"):
        env["SIMGCD_AIRCRAFT_ROOT"] = f"{DATA_DIR}/aircraft/fgvc-aircraft-2013b"
    else:
        env["SIMGCD_AIRCRAFT_ROOT"] = f"{DATA_DIR}/aircraft"
    # ImageNet-100 (expects root/train and root/val)
    if os.path.isdir(f"{DATA_DIR}/imagenet/train"):
        env["SIMGCD_IMAGENET_ROOT"] = f"{DATA_DIR}/imagenet"
    elif os.path.isdir(f"{DATA_DIR}/imagenet100/train"):
        env["SIMGCD_IMAGENET_ROOT"] = f"{DATA_DIR}/imagenet100"
    else:
        env["SIMGCD_IMAGENET_ROOT"] = f"{DATA_DIR}/imagenet"
    # Herbarium-19 (prefer /data/herbarium where small-train/small-train lives)
    if os.path.isdir(f"{DATA_DIR}/herbarium/small-train") or os.path.isdir(f"{DATA_DIR}/herbarium/train"):
        env["SIMGCD_HERBARIUM_ROOT"] = f"{DATA_DIR}/herbarium"
    else:
        env["SIMGCD_HERBARIUM_ROOT"] = f"{DATA_DIR}/herbarium19"
    return env


@app.function(
    image=image,
    volumes={STORAGE_DIR: storage_volume},
    cpu=2.0,
    memory=8192,
    timeout=900,
)
def prep_cache() -> str:
    """Ensure CIFAR-100 and DINOv2 ViT-B/14 cache exist on bacon-storage before parallel GPU fan-out."""
    import torch
    from torchvision.datasets import CIFAR100

    storage_volume.reload()
    os.makedirs(f"{DATA_DIR}/cifar100", exist_ok=True)
    os.makedirs(TORCH_CACHE_DIR, exist_ok=True)
    os.makedirs(OUT_ROOT, exist_ok=True)
    os.environ["TORCH_HOME"] = TORCH_CACHE_DIR

    if not os.path.isdir(f"{DATA_DIR}/cifar100/cifar-100-python"):
        print("[PREP] Downloading CIFAR-100 onto bacon-storage...", flush=True)
        CIFAR100(root=f"{DATA_DIR}/cifar100", train=True, download=True)
        CIFAR100(root=f"{DATA_DIR}/cifar100", train=False, download=True)
    else:
        print("[PREP] CIFAR-100 already present.", flush=True)

    dino_repo = f"{TORCH_CACHE_DIR}/hub/facebookresearch_dinov2_main"
    dino_weights = f"{TORCH_CACHE_DIR}/hub/checkpoints/dinov2_vitb14_pretrain.pth"
    if not (os.path.isfile(f"{dino_repo}/hubconf.py") and os.path.isfile(dino_weights)):
        print("[PREP] Caching DINOv2 ViT-B/14 hub repo & weights...", flush=True)
        torch.hub.set_dir(f"{TORCH_CACHE_DIR}/hub")
        torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", pretrained=True, trust_repo=True)
    else:
        print("[PREP] DINOv2 ViT-B/14 repo & weights already cached.", flush=True)

    env = _detect_data_env()
    for k in (
        "SIMGCD_CUB_ROOT", "SIMGCD_SCARS_ROOT", "SIMGCD_AIRCRAFT_ROOT",
        "SIMGCD_CIFAR100_ROOT", "SIMGCD_IMAGENET_ROOT", "SIMGCD_HERBARIUM_ROOT",
        "SIMGCD_DINO_REPO", "SIMGCD_DINO_WEIGHTS",
    ):
        v = env.get(k, "(unset)")
        exists = os.path.exists(v) if v != "(unset)" else False
        print(f"  [ENV] {k}={v} (exists={exists})", flush=True)

    storage_volume.commit()
    return "OK"


@app.function(
    image=image,
    gpu="L4",
    volumes={STORAGE_DIR: storage_volume},
    cpu=4.0,
    memory=16384,
    timeout=4 * 3600,
)
def run_bacon_job(job: Dict) -> str:
    """Execute one Official BaCon V2 training run on an L4 GPU and commit outputs inside its own folder."""
    storage_volume.reload()
    run_name = str(job["run_name"])
    run_dir = Path(OUT_ROOT) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "summary.json").is_file() and not job.get("overwrite", False):
        print(f"[SKIP DONE] {run_name} already exists on bacon-storage.", flush=True)
        return f"SKIP: {run_name}"

    env = _detect_data_env()
    cmd: List[str] = [
        "python", "-u", "sowf_a6000/train_bacon_killtest.py",
        "--run_name", run_name,
        "--dataset", str(job["dataset"]),
        "--seed", str(job.get("seed", 0)),
        "--epochs", str(job.get("epochs", 100)),
        "--batch_size", str(job.get("batch_size", 128)),
        "--num_workers", "4",
        # Official BaCon (NeurIPS 2023) parity hyperparameters
        "--dist_power", str(job.get("dist_power", 1.1)),
        "--memax_weight", str(job.get("memax_weight", 1.0)),
        "--cl_warmup", str(job.get("cl_warmup", 1)),
        "--known_sampling_power", str(job.get("known_sampling_power", 0.8)),
        "--novel_sampling_power", str(job.get("novel_sampling_power", 0.5)),
        "--freq_mode", str(job.get("freq_mode", "kmeans")),
        "--freq_ema", str(job.get("freq_ema", 0.5)),
        # SW-GCD / NO-PLDA / BIA arguments
        "--srd_weight", str(job.get("srd_weight", 0.0)),
        "--sowf_mode", str(job.get("sowf_mode", "wiener")),
        "--sowf_beta", str(job.get("sowf_beta", 0.20)),
        "--sowf_refresh", str(job.get("sowf_refresh", 0)),
        "--anchor_alpha", str(job.get("anchor_alpha", 1.00)),
        "--srd_tau_s", str(job.get("srd_tau_s", 0.15)),
        "--srd_tau_t", str(job.get("srd_tau_t", 0.10)),
        "--bia_lambda", str(job.get("bia_lambda", 0.0)),
        "--eval_epochs", str(job.get("eval_epochs", "30,60,100")),
        "--out_root", OUT_ROOT,
    ]
    if job.get("imb_ratio") is not None:
        cmd.extend(["--imb_ratio", str(job["imb_ratio"])])
    if job.get("adaptive_srd", False):
        cmd.append("--adaptive_srd")
    if job.get("auto_match_tau", False):
        cmd.append("--auto_match_tau")
    if job.get("use_ema_teacher", False):
        cmd.append("--use_ema_teacher")

    print(f"[MODAL L4] Launching {run_name}:\n  " + " ".join(cmd), flush=True)
    log_path = run_dir / "run.log"
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd, cwd=REMOTE_REPO, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            lf.write(line)
            if "[MILESTONE" in line or "[DONE]" in line:
                lf.flush()
                try:
                    storage_volume.commit()
                except Exception as exc:
                    print(f"[WARN] Interim commit skipped: {exc}", flush=True)
        rc = proc.wait()

    storage_volume.commit()
    if rc != 0:
        raise RuntimeError(f"Job {run_name} failed with exit code {rc}")
    return f"DONE: {run_name}"


@app.function(
    image=image,
    volumes={STORAGE_DIR: storage_volume},
    cpu=4.0,
    memory=8192,
    timeout=1800,
)
def run_mmf_summary() -> str:
    """Compute full 12-metric MMF table on all completed runs in OUT_ROOT."""
    storage_volume.reload()
    r1 = subprocess.run(
        ["python", "-u", "sowf_a6000/eval_full_mmf.py", "--out_root", OUT_ROOT, "--include_du"],
        cwd=REMOTE_REPO, capture_output=True, text=True,
    )
    r2 = subprocess.run(
        ["python", "-u", "sowf_a6000/summarize_a6000.py", "--out_root", OUT_ROOT],
        cwd=REMOTE_REPO, capture_output=True, text=True,
    )
    storage_volume.commit()
    out = (r1.stdout or "") + "\n" + (r1.stderr or "") + "\n" + (r2.stdout or "") + "\n" + (r2.stderr or "")
    print(out, flush=True)
    return out


# ---------------- ZERO-OVERLAP PACK DEFINITIONS ----------------

def _lt_arms(prefix: str, dataset: str, seed: int, imb_ratio: int | None = None, epochs: int = 100,
             eval_epochs: str = "30,60,100", include_plain: bool = True, include_sw: bool = True,
             include_noplda: bool = True, include_bia: bool = False, include_dual: bool = False) -> List[Dict]:
    base = dict(dataset=dataset, seed=seed, epochs=epochs, eval_epochs=eval_epochs)
    if imb_ratio is not None:
        base["imb_ratio"] = imb_ratio
    jobs: List[Dict] = []
    if include_plain:
        jobs.append(dict(run_name=f"{prefix}_s{seed}_{epochs}ep_plain", srd_weight=0.0, **base))
    if include_sw:
        jobs.append(dict(run_name=f"{prefix}_s{seed}_{epochs}ep_swgcd_t0w", srd_weight=2.0, sowf_mode="wiener",
                         sowf_refresh=0, anchor_alpha=1.00, adaptive_srd=True, **base))
    if include_dual:
        jobs.append(dict(run_name=f"{prefix}_s{seed}_{epochs}ep_swgcd_t0d", srd_weight=2.0, sowf_mode="dual_pow",
                         sowf_refresh=0, anchor_alpha=1.00, adaptive_srd=True, **base))
    if include_noplda:
        jobs.append(dict(run_name=f"{prefix}_s{seed}_{epochs}ep_noplda_t0", srd_weight=2.0, sowf_mode="raw",
                         sowf_refresh=0, anchor_alpha=1.00, adaptive_srd=True, auto_match_tau=True, **base))
    if include_bia:
        jobs.append(dict(run_name=f"{prefix}_s{seed}_{epochs}ep_bia004", srd_weight=0.0, bia_lambda=0.004, **base))
    return jobs


def _fg_a0_arms(prefix: str, dataset: str, seed: int, include_bia: bool = False) -> List[Dict]:
    base = dict(dataset=dataset, imb_ratio=10, seed=seed, epochs=100, eval_epochs="30,60,100")
    jobs = [
        dict(run_name=f"{prefix}_s{seed}_100ep_plain", srd_weight=0.0, **base),
        dict(run_name=f"{prefix}_s{seed}_100ep_swgcd_a0", srd_weight=2.0, sowf_mode="dual_pow",
             sowf_refresh=10, anchor_alpha=0.00, adaptive_srd=True, **base),
        dict(run_name=f"{prefix}_s{seed}_100ep_noplda_a0", srd_weight=2.0, sowf_mode="raw",
             sowf_refresh=10, anchor_alpha=0.00, adaptive_srd=True, auto_match_tau=True, **base),
    ]
    if include_bia:
        jobs.append(dict(run_name=f"{prefix}_s{seed}_100ep_bia004", srd_weight=0.0, bia_lambda=0.004, **base))
    return jobs


PACKS: Dict[str, List[Dict]] = {
    # Pack 1 -> alo123 (~$9.35 left, est. ~$3.80 for 10 L4 runs)
    "alo123": (
        # CUB-200 IR=10 s0 (3 arms, t0d matches prior winning BaCon CUB config)
        [
            dict(run_name="bacon_v2_cub_s0_100ep_plain", dataset="cub", imb_ratio=10, seed=0, epochs=100,
                 srd_weight=0.0, eval_epochs="30,60,100"),
            dict(run_name="bacon_v2_cub_s0_100ep_swgcd_t0d", dataset="cub", imb_ratio=10, seed=0, epochs=100,
                 srd_weight=2.0, sowf_mode="dual_pow", sowf_refresh=0, anchor_alpha=1.00, adaptive_srd=True,
                 eval_epochs="30,60,100"),
            dict(run_name="bacon_v2_cub_s0_100ep_noplda_t0", dataset="cub", imb_ratio=10, seed=0, epochs=100,
                 srd_weight=2.0, sowf_mode="raw", sowf_refresh=0, anchor_alpha=1.00, adaptive_srd=True,
                 auto_match_tau=True, eval_epochs="30,60,100"),
        ]
        # Cars-196 IR=10 s0 (3 arms)
        + _fg_a0_arms("bacon_v2_cars", "scars", seed=0, include_bia=False)
        # CIFAR-100-LT IR=100 s0 (4 arms incl. BIA ICLR 2026)
        + _lt_arms("bacon_v2_c100_ir100", "cifar100", seed=0, imb_ratio=100, include_bia=True)
    ),
    # Pack 2 -> wsthreeplh27 (~$29.99 left, est. ~$7.20 for 13 L4 runs)
    "wsthreeplh27": (
        # CIFAR-100-LT IR=50: s0 complements A6000 (plain & swgcd_t0w on A6000) + full s1 & s2 -> 3-seed 9/9!
        _lt_arms("bacon_v2_c100_ir50", "cifar100", seed=0, imb_ratio=50,
                 include_plain=False, include_sw=False, include_noplda=True, include_bia=True, include_dual=True)
        + _lt_arms("bacon_v2_c100_ir50", "cifar100", seed=1, imb_ratio=50)
        + _lt_arms("bacon_v2_c100_ir50", "cifar100", seed=2, imb_ratio=50)
        # Herbarium-19 (683 classes, natural LT, 50 ep, s0: 4 arms incl. BIA)
        + [
            dict(run_name="bacon_v2_herb19_s0_50ep_plain", dataset="herbarium_19", seed=0, epochs=50,
                 srd_weight=0.0, eval_epochs="15,30,50"),
            dict(run_name="bacon_v2_herb19_s0_50ep_swgcd", dataset="herbarium_19", seed=0, epochs=50,
                 srd_weight=2.0, sowf_mode="dual_pow", sowf_beta=0.20, sowf_refresh=10, anchor_alpha=0.35,
                 adaptive_srd=True, eval_epochs="15,30,50"),
            dict(run_name="bacon_v2_herb19_s0_50ep_noplda", dataset="herbarium_19", seed=0, epochs=50,
                 srd_weight=2.0, sowf_mode="raw", sowf_refresh=10, anchor_alpha=0.35,
                 adaptive_srd=True, auto_match_tau=True, eval_epochs="15,30,50"),
            dict(run_name="bacon_v2_herb19_s0_50ep_bia004", dataset="herbarium_19", seed=0, epochs=50,
                 srd_weight=0.0, bia_lambda=0.004, eval_epochs="15,30,50"),
        ]
    ),
    # Pack 3 -> tam08 ($30.00 left, HAS imagenet + aircraft!, est. ~$6.90 for 17 L4 runs)
    "tam08": (
        # ImageNet-100-LT IR=213: s0 BIA (pairs with A6000 s0 plain/swgcd/noplda & EMA) + full s1 & s2 -> 3-seed 9/9!
        _lt_arms("bacon_v2_in100", "imagenet_100", seed=0, eval_epochs="15,30,50,100",
                 include_plain=False, include_sw=False, include_noplda=False, include_bia=True)
        + _lt_arms("bacon_v2_in100", "imagenet_100", seed=1, eval_epochs="15,30,50,100")
        + _lt_arms("bacon_v2_in100", "imagenet_100", seed=2, eval_epochs="15,30,50,100")
        # FGVC-Aircraft-100 IR=10: FULL 3-seed 9/9 + s0 BIA!
        + _fg_a0_arms("bacon_v2_air", "aircraft", seed=0, include_bia=True)
        + _fg_a0_arms("bacon_v2_air", "aircraft", seed=1, include_bia=False)
        + _fg_a0_arms("bacon_v2_air", "aircraft", seed=2, include_bia=False)
    ),
}


@app.local_entrypoint()
def launch_pack(pack: str = "alo123") -> None:
    if pack not in PACKS:
        raise ValueError(f"Unknown pack {pack!r}. Choose from {list(PACKS.keys())}")
    jobs = PACKS[pack]
    print(f"[LAUNCH] Pack={pack} | {len(jobs)} Official BaCon V2 L4 jobs", flush=True)
    prep_cache.remote()
    for j in jobs:
        h = run_bacon_job.spawn(j)
        print(f"  [SPAWNED] {j['run_name']:42s} | ds={j['dataset']:12s} | call_id={h.object_id}", flush=True)
    print(f"\nAll {len(jobs)} L4 jobs spawned detached for pack '{pack}'! Exiting local entrypoint.", flush=True)


@app.local_entrypoint()
def summarize() -> None:
    run_mmf_summary.remote()
