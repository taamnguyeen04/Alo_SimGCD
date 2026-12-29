"""Investigation V3 — B5-Cross: Decisive Host x Dataset Cross-Check on Modal L4!
Tests whether the Two-Regime split (Domain-Shift vs Near-Pretrain) holds when SWAPPING hosts:
  --pack tam11_c100_simgcd : SimGCD on CIFAR-100 IR50 (host_default, host_lr02, raw_cal, within_only, dual_pow)
  --pack tam12_air_bacon   : BaCon  on Aircraft  IR10 (host_default, host_lr02, raw_cal, within_only, dual_pow)
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Dict, List
import modal

APP_NAME = "v3-b5-crosscheck-l4"
WORKTREE_ROOT = Path(r"D:\gcd-hosts\research_redesign\a6000_worktree")
REMOTE_REPO = "/root/simgcd"
STORAGE_DIR = "/bacon-storage"
DATA_DIR = f"{STORAGE_DIR}/data"
OUT_ROOT = f"{STORAGE_DIR}/outputs/investigation_v3_b5_cross"
TORCH_CACHE_DIR = f"{STORAGE_DIR}/torch-cache"

PATCH_SCRIPT = r"""
from pathlib import Path
for fn in ("train_simgcd_killtest.py", "train_bacon_killtest.py"):
    p = Path("/root/simgcd/sowf_a6000") / fn
    s = p.read_text(encoding="utf-8")
    old_c = 'choices=["raw", "wiener", "dual_pow", "eb_sat"]'
    new_c = 'choices=["raw", "wiener", "dual_pow", "eb_sat", "w_nuis", "zca_total"]'
    if old_c in s:
        s = s.replace(old_c, new_c)
        p.write_text(s, encoding="utf-8")
print("[PATCH] Trainers ready for B5-Cross.", flush=True)
"""

app = modal.App(APP_NAME)
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("loguru", "numpy<2", "pandas", "scikit-learn", "scipy", "tqdm", "pillow", "torch", "torchvision")
    .add_local_dir(
        str(WORKTREE_ROOT),
        remote_path=REMOTE_REPO,
        ignore=["dev_outputs", "__pycache__", ".git", "venv", ".venv", "outputs", "kaggle_out", "claude", "log", "*.pth", "*.npz"],
    )
)
storage_volume = modal.Volume.from_name("bacon-storage", create_if_missing=True)


def _detect_data_env() -> Dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = "4"
    env["TORCH_HOME"] = TORCH_CACHE_DIR
    dino_repo = f"{TORCH_CACHE_DIR}/hub/facebookresearch_dinov2_main"
    dino_weights = f"{TORCH_CACHE_DIR}/hub/checkpoints/dinov2_vitb14_pretrain.pth"
    if os.path.isfile(f"{dino_repo}/hubconf.py"):
        env["SIMGCD_DINO_REPO"] = dino_repo
    if os.path.isfile(dino_weights):
        env["SIMGCD_DINO_WEIGHTS"] = dino_weights
    env["SIMGCD_CIFAR100_ROOT"] = f"{DATA_DIR}/cifar100"
    env["SIMGCD_AIRCRAFT_ROOT"] = (
        f"{DATA_DIR}/aircraft/fgvc-aircraft-2013b"
        if os.path.isdir(f"{DATA_DIR}/aircraft/fgvc-aircraft-2013b/data/images")
        else f"{DATA_DIR}/aircraft"
    )
    return env


@app.function(image=image, volumes={STORAGE_DIR: storage_volume}, gpu="L4", cpu=4.0, memory=24576, timeout=14400)
def run_one_job(spec: Dict[str, object]) -> str:
    env = _detect_data_env()
    os.makedirs(OUT_ROOT, exist_ok=True)
    subprocess.run(["python3", "-c", PATCH_SCRIPT], check=True, env=env)
    script = "sowf_a6000/train_bacon_killtest.py" if spec["host"] == "bacon" else "sowf_a6000/train_simgcd_killtest.py"
    cmd: List[str] = [
        "python3", "-u", script,
        "--dataset", str(spec["dataset"]),
        "--imb_ratio", str(spec["imb_ratio"]),
        "--seed", str(spec.get("seed", 0)),
        "--epochs", str(spec.get("epochs", 100)),
        "--batch_size", "128",
        "--num_workers", "4",
        "--grad_from_block", "11",
        "--bb_lr_scale", str(spec.get("bb_lr_mult", 1.0)),
        "--sowf_mode", str(spec["sowf_mode"]),
        "--srd_weight", str(spec["srd_weight"]),
        "--srd_tau_t", str(spec.get("srd_tau_t", 0.10)),
        "--srd_tau_s", "0.15",
        "--anchor_alpha", str(spec.get("anchor_alpha", 1.0)),
        "--sowf_refresh", str(spec.get("refresh_every", 10)),
        "--out_root", OUT_ROOT,
        "--run_name", str(spec["run_name"]),
        "--eval_epochs", "50,100",
        "--no_save_ckpt",
        "--overwrite",
    ]
    if spec["host"] == "bacon":
        cmd.extend(["--backbone", "dinov2_vitb14"])
    print(f"[B5-CROSS] Launching {spec['run_name']} ({spec['host']} on {spec['dataset']})", flush=True)
    subprocess.run(cmd, cwd=REMOTE_REPO, env=env, check=True)
    storage_volume.commit()
    return f"DONE: {spec['run_name']}"


PACKS: Dict[str, List[Dict[str, object]]] = {
    "tam11_c100_simgcd": [
        {"run_name": "v3_c100ir50_simgcd_s0_host_default", "host": "simgcd", "dataset": "cifar100", "imb_ratio": 50, "sowf_mode": "dual_pow", "srd_weight": 0.0, "bb_lr_mult": 1.0},
        {"run_name": "v3_c100ir50_simgcd_s0_host_lr02",    "host": "simgcd", "dataset": "cifar100", "imb_ratio": 50, "sowf_mode": "dual_pow", "srd_weight": 0.0, "bb_lr_mult": 0.2},
        {"run_name": "v3_c100ir50_simgcd_s0_raw_cal",      "host": "simgcd", "dataset": "cifar100", "imb_ratio": 50, "sowf_mode": "raw",      "srd_weight": 2.0, "bb_lr_mult": 1.0},
        {"run_name": "v3_c100ir50_simgcd_s0_within_only",  "host": "simgcd", "dataset": "cifar100", "imb_ratio": 50, "sowf_mode": "w_nuis",   "srd_weight": 2.0, "bb_lr_mult": 1.0},
        {"run_name": "v3_c100ir50_simgcd_s0_dual_pow",     "host": "simgcd", "dataset": "cifar100", "imb_ratio": 50, "sowf_mode": "dual_pow", "srd_weight": 2.0, "bb_lr_mult": 1.0},
    ],
    "tam12_air_bacon": [
        {"run_name": "v3_air_bacon_s0_host_default", "host": "bacon", "dataset": "aircraft", "imb_ratio": 10, "sowf_mode": "dual_pow", "srd_weight": 0.0, "bb_lr_mult": 1.0},
        {"run_name": "v3_air_bacon_s0_host_lr02",    "host": "bacon", "dataset": "aircraft", "imb_ratio": 10, "sowf_mode": "dual_pow", "srd_weight": 0.0, "bb_lr_mult": 0.2},
        {"run_name": "v3_air_bacon_s0_raw_cal",      "host": "bacon", "dataset": "aircraft", "imb_ratio": 10, "sowf_mode": "raw",      "srd_weight": 2.0, "bb_lr_mult": 1.0},
        {"run_name": "v3_air_bacon_s0_within_only",  "host": "bacon", "dataset": "aircraft", "imb_ratio": 10, "sowf_mode": "w_nuis",   "srd_weight": 2.0, "bb_lr_mult": 1.0},
        {"run_name": "v3_air_bacon_s0_dual_pow",     "host": "bacon", "dataset": "aircraft", "imb_ratio": 10, "sowf_mode": "dual_pow", "srd_weight": 2.0, "bb_lr_mult": 1.0},
    ],
}


@app.local_entrypoint()
def launch_pack(pack: str):
    specs = PACKS[pack]
    print(f"[B5-CROSS] Spawning {len(specs)} parallel L4 jobs for pack={pack}", flush=True)
    results = list(run_one_job.map(specs))
    for r in results:
        print(" ", r)
