"""ICML Investigation — Isolated Modal L4 Launcher for E4 & E2-H2 Controlled Ablations.

Never modifies original host repositories on disk; instead patches `spectral_filter.py`
and trainer argparse choices cleanly inside the ephemeral Modal container image to add:
  - `w_nuis`          (within-class whitening only)
  - `zca_total`       (total-covariance whitening only)
  - `shuffled_known`  (exact dual_pow pipeline with class-count-preserving shuffled y_lab)
  - `random_basis`    (random orthogonal basis with exact matched singular-value spectrum of dual_pow)

Packs mapped cleanly across the 4 verified Modal profiles:
  --pack tam04 : IN100-LT (SimGCD, 100 ep) — Calibrated Raw, Within-Only, Shuffled-Known, Full SW-GCD
  --pack tam10 : CIFAR-100 IR50 (BaCon V2, 100 ep) — Host LR-tuned (bb_lr=0.2), Calibrated Raw, Within-Only, Total-Whiten
  --pack tam11 : CIFAR-100 IR50 (BaCon V2, 100 ep) — Shuffled-Known, Random-Basis, Wiener (beta=0), Full SW-GCD
  --pack tam12 : E2-H2 Paired LT vs Balanced (CIFAR-100, SimGCD) + Aircraft E4 (Shuffled-Known vs Full SW-GCD)
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Dict, List

import modal

APP_NAME = "icml-e4-controlled-l4"
WORKTREE_ROOT = Path(r"D:\gcd-hosts\research_redesign\a6000_worktree")
REMOTE_REPO = "/root/simgcd"
STORAGE_DIR = "/bacon-storage"
DATA_DIR = f"{STORAGE_DIR}/data"
OUT_ROOT = f"{STORAGE_DIR}/outputs/icml_e4_20261228"
TORCH_CACHE_DIR = f"{STORAGE_DIR}/torch-cache"

PATCH_SCRIPT = r"""
from pathlib import Path

sf = Path("/root/simgcd/sowf_a6000/spectral_filter.py")
txt = sf.read_text(encoding="utf-8")
if "shuffled_known" not in txt:
    # 1. Add shuffled_known before sw computation
    old_hook = "        uniq_k = np.unique(yl)"
    new_hook = (
        "        if self.mode == 'shuffled_known':\n"
        "            rng_shuf = np.random.default_rng(12345)\n"
        "            yl = rng_shuf.permutation(yl)\n"
        "        uniq_k = np.unique(yl)"
    )
    assert old_hook in txt, "hook1 not found"
    txt = txt.replace(old_hook, new_hook, 1)

    # 2. Handle shuffled_known & random_basis in gain/T section
    old_dp = '        elif self.mode == "dual_pow":\n            gain = (gamma ** (-self.dual_beta)) * np.sqrt(np.maximum(0.0, 1.0 - self.gamma_floor / gamma))'
    new_dp = (
        '        elif self.mode in ("dual_pow", "shuffled_known", "random_basis"):\n'
        '            gain = (gamma ** (-self.dual_beta)) * np.sqrt(np.maximum(0.0, 1.0 - self.gamma_floor / gamma))'
    )
    assert old_dp in txt, "hook2 not found"
    txt = txt.replace(old_dp, new_dp, 1)

    old_t = "        T = sw_inv_half @ (U * gain[None, :]) @ U.T"
    new_t = (
        "        T = sw_inv_half @ (U * gain[None, :]) @ U.T\n"
        "        if self.mode == 'random_basis':\n"
        "            # Preserve EXACT singular-value spectrum of dual_pow T, destroy all semantic directionality\n"
        "            _, svals, _ = np.linalg.svd(T, full_matrices=False)\n"
        "            rng_rb = np.random.default_rng(54321)\n"
        "            Q_rand, _ = np.linalg.qr(rng_rb.standard_normal((D, D)))\n"
        "            T = (Q_rand * svals[None, :]) @ Q_rand.T"
    )
    assert old_t in txt, "hook3 not found"
    txt = txt.replace(old_t, new_t, 1)
    sf.write_text(txt, encoding="utf-8")

# Expand argparse choices in both killtest trainers & add l2sp_feat baseline hook
for fn in ("train_simgcd_killtest.py", "train_bacon_killtest.py"):
    p = Path("/root/simgcd/sowf_a6000") / fn
    s = p.read_text(encoding="utf-8")
    old_c = 'choices=["raw", "wiener", "dual_pow", "eb_sat"]'
    new_c = 'choices=["raw", "wiener", "dual_pow", "eb_sat", "w_nuis", "zca_total", "shuffled_known", "random_basis", "l2sp_feat"]'
    if old_c in s:
        s = s.replace(old_c, new_c)
    if fn == "train_simgcd_killtest.py" and "l2sp_feat" in s and "args.sowf_mode == 'l2sp_feat'" not in s:
        old_l = (
            "            if use_srd:\n"
            "                srd_loss = spectral_relational_distill_loss("
        )
        new_l = (
            "            if use_srd and args.sowf_mode == 'l2sp_feat':\n"
            "                srd_loss = (1.0 - (F.normalize(s_cls.float(), dim=-1) * F.normalize(e0_cls.float(), dim=-1)).sum(dim=-1)).mean()\n"
            "                loss = loss + eff_srd_weight * srd_loss\n"
            "            elif use_srd:\n"
            "                srd_loss = spectral_relational_distill_loss("
        )
        if old_l in s:
            s = s.replace(old_l, new_l, 1)
    p.write_text(s, encoding="utf-8")
if "l2sp_feat" not in txt:
    txt = sf.read_text(encoding="utf-8")
    txt = txt.replace(
        'if self.mode == "raw":',
        'if self.mode in ("raw", "l2sp_feat"):',
        1,
    )
    sf.write_text(txt, encoding="utf-8")
print("[PATCH] spectral_filter + trainers patched cleanly for E4 controls (+l2sp_feat).", flush=True)
"""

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
        str(WORKTREE_ROOT),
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

    env["SIMGCD_CUB_ROOT"] = f"{DATA_DIR}/cub" if os.path.isdir(f"{DATA_DIR}/cub/CUB_200_2011") else DATA_DIR
    env["SIMGCD_SCARS_ROOT"] = f"{DATA_DIR}/cars"
    env["SIMGCD_CIFAR100_ROOT"] = f"{DATA_DIR}/cifar100"
    env["SIMGCD_AIRCRAFT_ROOT"] = (
        f"{DATA_DIR}/aircraft/fgvc-aircraft-2013b"
        if os.path.isdir(f"{DATA_DIR}/aircraft/fgvc-aircraft-2013b/data/images")
        else f"{DATA_DIR}/aircraft"
    )
    env["SIMGCD_IMAGENET_ROOT"] = (
        f"{DATA_DIR}/imagenet"
        if os.path.isdir(f"{DATA_DIR}/imagenet/train")
        else f"{DATA_DIR}/imagenet100"
    )
    env["SIMGCD_HERBARIUM_ROOT"] = (
        f"{DATA_DIR}/herbarium"
        if os.path.isdir(f"{DATA_DIR}/herbarium/small-train")
        else f"{DATA_DIR}/herbarium19"
    )
    return env


@app.function(
    image=image,
    volumes={STORAGE_DIR: storage_volume},
    cpu=2.0,
    memory=8192,
    timeout=900,
)
def prep_cache() -> str:
    import torch
    from torchvision.datasets import CIFAR100

    storage_volume.reload()
    os.makedirs(f"{DATA_DIR}/cifar100", exist_ok=True)
    os.makedirs(TORCH_CACHE_DIR, exist_ok=True)
    os.makedirs(OUT_ROOT, exist_ok=True)
    os.environ["TORCH_HOME"] = TORCH_CACHE_DIR

    if not os.path.isdir(f"{DATA_DIR}/cifar100/cifar-100-python"):
        CIFAR100(root=f"{DATA_DIR}/cifar100", train=True, download=True)
        CIFAR100(root=f"{DATA_DIR}/cifar100", train=False, download=True)

    dino_repo = f"{TORCH_CACHE_DIR}/hub/facebookresearch_dinov2_main"
    dino_weights = f"{TORCH_CACHE_DIR}/hub/checkpoints/dinov2_vitb14_pretrain.pth"
    if not (os.path.isfile(f"{dino_repo}/hubconf.py") and os.path.isfile(dino_weights)):
        torch.hub.set_dir(f"{TORCH_CACHE_DIR}/hub")
        torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", pretrained=True, trust_repo=True)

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
def run_e4_job(job: Dict) -> str:
    storage_volume.reload()
    os.makedirs(OUT_ROOT, exist_ok=True)

    # Apply isolated in-container patch for E4 control modes
    subprocess.run(["python", "-c", PATCH_SCRIPT], check=True)

    env = _detect_data_env()
    trainer = (
        "sowf_a6000/train_bacon_killtest.py"
        if job["host"] == "bacon"
        else "sowf_a6000/train_simgcd_killtest.py"
    )
    cmd: List[str] = [
        "python", "-u", trainer,
        "--run_name", str(job["run_name"]),
        "--dataset", str(job["dataset"]),
        "--seed", str(job.get("seed", 0)),
        "--epochs", str(job.get("epochs", 100)),
        "--num_workers", "4",
        "--srd_weight", str(job.get("srd_weight", 0.0)),
        "--sowf_mode", str(job.get("sowf_mode", "dual_pow")),
        "--sowf_beta", str(job.get("sowf_beta", 0.20)),
        "--sowf_refresh", str(job.get("sowf_refresh", 0)),
        "--anchor_alpha", str(job.get("anchor_alpha", 1.0)),
        "--srd_tau_s", str(job.get("srd_tau_s", 0.15)),
        "--srd_tau_t", str(job.get("srd_tau_t", 0.10)),
        "--eval_epochs", str(job.get("eval_epochs", "30,60,100")),
        "--out_root", OUT_ROOT,
    ]
    if job.get("imb_ratio") is not None:
        cmd += ["--imb_ratio", str(job["imb_ratio"])]
    if job.get("adaptive_srd", False):
        cmd.append("--adaptive_srd")
    if job.get("auto_match_tau", False):
        cmd.append("--auto_match_tau")
    if job.get("bb_lr_scale") is not None:
        cmd += ["--bb_lr_scale", str(job["bb_lr_scale"])]
    if job.get("extra_args"):
        cmd.extend(job["extra_args"])

    print(f"[ICML E4 L4] {job['run_name']}:\n  " + " ".join(cmd), flush=True)
    proc = subprocess.Popen(
        cmd, cwd=REMOTE_REPO, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        if "[MILESTONE" in line or "[DONE]" in line:
            try:
                storage_volume.commit()
            except Exception:
                pass
    rc = proc.wait()
    if rc != 0:
        storage_volume.commit()
        raise RuntimeError(f"Job {job['run_name']} failed rc={rc}")

    subprocess.run(
        ["python", "-u", "sowf_a6000/eval_full_mmf.py", "--out_root", OUT_ROOT, "--include_du"],
        cwd=REMOTE_REPO, env=env, check=False,
    )
    storage_volume.commit()
    return f"DONE: {job['run_name']}"


PACKS: Dict[str, List[Dict]] = {
    # tam04: IN100-LT (SimGCD, 100 ep, seed 0) — 4 isolated E4 controls
    "tam04": [
        dict(host="simgcd", run_name="e4_in100_simgcd_raw_cal", dataset="imagenet_100", seed=0, epochs=100,
             srd_weight=2.0, sowf_mode="raw", sowf_refresh=0, anchor_alpha=1.0, adaptive_srd=True, auto_match_tau=True),
        dict(host="simgcd", run_name="e4_in100_simgcd_within_only", dataset="imagenet_100", seed=0, epochs=100,
             srd_weight=2.0, sowf_mode="w_nuis", sowf_refresh=0, anchor_alpha=1.0, adaptive_srd=True),
        dict(host="simgcd", run_name="e4_in100_simgcd_shuffled_known", dataset="imagenet_100", seed=0, epochs=100,
             srd_weight=2.0, sowf_mode="shuffled_known", sowf_refresh=0, anchor_alpha=1.0, adaptive_srd=True),
        dict(host="simgcd", run_name="e4_in100_simgcd_dual_pow", dataset="imagenet_100", seed=0, epochs=100,
             srd_weight=2.0, sowf_mode="dual_pow", sowf_refresh=0, anchor_alpha=1.0, adaptive_srd=True),
    ],
    # tam10: CIFAR-100 IR50 (BaCon V2 — golden counterexample) part 1
    "tam10": [
        dict(host="bacon", run_name="e4_c100ir50_bacon_lr02_tuned", dataset="cifar100", imb_ratio=50, seed=0, epochs=100,
             srd_weight=0.0, bb_lr_scale=0.2),
        dict(host="bacon", run_name="e4_c100ir50_bacon_raw_cal", dataset="cifar100", imb_ratio=50, seed=0, epochs=100,
             srd_weight=2.0, sowf_mode="raw", sowf_refresh=0, anchor_alpha=1.0, adaptive_srd=True, auto_match_tau=True),
        dict(host="bacon", run_name="e4_c100ir50_bacon_within_only", dataset="cifar100", imb_ratio=50, seed=0, epochs=100,
             srd_weight=2.0, sowf_mode="w_nuis", sowf_refresh=0, anchor_alpha=1.0, adaptive_srd=True),
        dict(host="bacon", run_name="e4_c100ir50_bacon_zca_total", dataset="cifar100", imb_ratio=50, seed=0, epochs=100,
             srd_weight=2.0, sowf_mode="zca_total", sowf_refresh=0, anchor_alpha=1.0, adaptive_srd=True),
    ],
    # tam11: CIFAR-100 IR50 (BaCon V2 — golden counterexample) part 2
    "tam11": [
        dict(host="bacon", run_name="e4_c100ir50_bacon_shuffled_known", dataset="cifar100", imb_ratio=50, seed=0, epochs=100,
             srd_weight=2.0, sowf_mode="shuffled_known", sowf_refresh=0, anchor_alpha=1.0, adaptive_srd=True),
        dict(host="bacon", run_name="e4_c100ir50_bacon_random_basis", dataset="cifar100", imb_ratio=50, seed=0, epochs=100,
             srd_weight=2.0, sowf_mode="random_basis", sowf_refresh=0, anchor_alpha=1.0, adaptive_srd=True),
        dict(host="bacon", run_name="e4_c100ir50_bacon_wiener", dataset="cifar100", imb_ratio=50, seed=0, epochs=100,
             srd_weight=2.0, sowf_mode="wiener", sowf_refresh=0, anchor_alpha=1.0, adaptive_srd=True),
        dict(host="bacon", run_name="e4_c100ir50_bacon_dual_pow", dataset="cifar100", imb_ratio=50, seed=0, epochs=100,
             srd_weight=2.0, sowf_mode="dual_pow", sowf_refresh=0, anchor_alpha=1.0, adaptive_srd=True),
    ],
    # tam12: Aircraft E4 (Domain-Shift regime) + C100 IR20 vs IR100 paired contrast (E2-H2)
    "tam12": [
        dict(host="simgcd", run_name="e4_air_simgcd_shuffled_known", dataset="aircraft", imb_ratio=10, seed=0, epochs=100,
             srd_weight=2.0, sowf_mode="shuffled_known", sowf_refresh=10, anchor_alpha=0.35, adaptive_srd=True),
        dict(host="simgcd", run_name="e4_air_simgcd_random_basis", dataset="aircraft", imb_ratio=10, seed=0, epochs=100,
             srd_weight=2.0, sowf_mode="random_basis", sowf_refresh=10, anchor_alpha=0.35, adaptive_srd=True),
        dict(host="simgcd", run_name="e4_air_simgcd_within_only", dataset="aircraft", imb_ratio=10, seed=0, epochs=100,
             srd_weight=2.0, sowf_mode="w_nuis", sowf_refresh=10, anchor_alpha=0.35, adaptive_srd=True),
        dict(host="simgcd", run_name="e4_air_simgcd_dual_pow", dataset="aircraft", imb_ratio=10, seed=0, epochs=100,
             srd_weight=2.0, sowf_mode="dual_pow", sowf_refresh=10, anchor_alpha=0.35, adaptive_srd=True),
    ],
    # Wave 2: 3-seed confirmation on CIFAR-100 IR50 (s1 on tam10, s2 on tam11), Aircraft s1 (tam12), and E2-H2 LT vs Balanced (tam04)
    "tam10_c100_s1": [
        dict(host="bacon", run_name="e4_c100ir50_s1_bacon_raw_cal", dataset="cifar100", imb_ratio=50, seed=1, epochs=100,
             srd_weight=2.0, sowf_mode="raw", sowf_refresh=0, anchor_alpha=1.0, adaptive_srd=True, auto_match_tau=True),
        dict(host="bacon", run_name="e4_c100ir50_s1_bacon_shuffled_known", dataset="cifar100", imb_ratio=50, seed=1, epochs=100,
             srd_weight=2.0, sowf_mode="shuffled_known", sowf_refresh=0, anchor_alpha=1.0, adaptive_srd=True),
        dict(host="bacon", run_name="e4_c100ir50_s1_bacon_within_only", dataset="cifar100", imb_ratio=50, seed=1, epochs=100,
             srd_weight=2.0, sowf_mode="w_nuis", sowf_refresh=0, anchor_alpha=1.0, adaptive_srd=True),
        dict(host="bacon", run_name="e4_c100ir50_s1_bacon_dual_pow", dataset="cifar100", imb_ratio=50, seed=1, epochs=100,
             srd_weight=2.0, sowf_mode="dual_pow", sowf_refresh=0, anchor_alpha=1.0, adaptive_srd=True),
    ],
    "tam11_c100_s2": [
        dict(host="bacon", run_name="e4_c100ir50_s2_bacon_raw_cal", dataset="cifar100", imb_ratio=50, seed=2, epochs=100,
             srd_weight=2.0, sowf_mode="raw", sowf_refresh=0, anchor_alpha=1.0, adaptive_srd=True, auto_match_tau=True),
        dict(host="bacon", run_name="e4_c100ir50_s2_bacon_shuffled_known", dataset="cifar100", imb_ratio=50, seed=2, epochs=100,
             srd_weight=2.0, sowf_mode="shuffled_known", sowf_refresh=0, anchor_alpha=1.0, adaptive_srd=True),
        dict(host="bacon", run_name="e4_c100ir50_s2_bacon_within_only", dataset="cifar100", imb_ratio=50, seed=2, epochs=100,
             srd_weight=2.0, sowf_mode="w_nuis", sowf_refresh=0, anchor_alpha=1.0, adaptive_srd=True),
        dict(host="bacon", run_name="e4_c100ir50_s2_bacon_dual_pow", dataset="cifar100", imb_ratio=50, seed=2, epochs=100,
             srd_weight=2.0, sowf_mode="dual_pow", sowf_refresh=0, anchor_alpha=1.0, adaptive_srd=True),
    ],
    "tam12_air_s1": [
        dict(host="simgcd", run_name="e4_air_s1_simgcd_random_basis", dataset="aircraft", imb_ratio=10, seed=1, epochs=100,
             srd_weight=2.0, sowf_mode="random_basis", sowf_refresh=10, anchor_alpha=0.35, adaptive_srd=True),
        dict(host="simgcd", run_name="e4_air_s1_simgcd_shuffled_known", dataset="aircraft", imb_ratio=10, seed=1, epochs=100,
             srd_weight=2.0, sowf_mode="shuffled_known", sowf_refresh=10, anchor_alpha=0.35, adaptive_srd=True),
        dict(host="simgcd", run_name="e4_air_s1_simgcd_within_only", dataset="aircraft", imb_ratio=10, seed=1, epochs=100,
             srd_weight=2.0, sowf_mode="w_nuis", sowf_refresh=10, anchor_alpha=0.35, adaptive_srd=True),
        dict(host="simgcd", run_name="e4_air_s1_simgcd_dual_pow", dataset="aircraft", imb_ratio=10, seed=1, epochs=100,
             srd_weight=2.0, sowf_mode="dual_pow", sowf_refresh=10, anchor_alpha=0.35, adaptive_srd=True),
    ],
    "tam12_air_s2": [
        dict(host="simgcd", run_name="e4_air_s2_simgcd_random_basis", dataset="aircraft", imb_ratio=10, seed=2, epochs=100,
             srd_weight=2.0, sowf_mode="random_basis", sowf_refresh=10, anchor_alpha=0.35, adaptive_srd=True),
        dict(host="simgcd", run_name="e4_air_s2_simgcd_shuffled_known", dataset="aircraft", imb_ratio=10, seed=2, epochs=100,
             srd_weight=2.0, sowf_mode="shuffled_known", sowf_refresh=10, anchor_alpha=0.35, adaptive_srd=True),
        dict(host="simgcd", run_name="e4_air_s2_simgcd_within_only", dataset="aircraft", imb_ratio=10, seed=2, epochs=100,
             srd_weight=2.0, sowf_mode="w_nuis", sowf_refresh=10, anchor_alpha=0.35, adaptive_srd=True),
        dict(host="simgcd", run_name="e4_air_s2_simgcd_dual_pow", dataset="aircraft", imb_ratio=10, seed=2, epochs=100,
             srd_weight=2.0, sowf_mode="dual_pow", sowf_refresh=10, anchor_alpha=0.35, adaptive_srd=True),
    ],
    "tam04_e2h2": [
        # E2-H2 Paired Long-Tail (IR=50 vs IR=1) on CUB-200 (exact same classes, seed 0, SimGCD)
        dict(host="simgcd", run_name="e2h2_cub_ir1_frozen", dataset="cub", imb_ratio=1, seed=0, epochs=50,
             srd_weight=0.0, bb_lr_scale=0.0, eval_epochs="50"),
        dict(host="simgcd", run_name="e2h2_cub_ir1_trained", dataset="cub", imb_ratio=1, seed=0, epochs=50,
             srd_weight=0.0, bb_lr_scale=1.0, eval_epochs="50"),
        dict(host="simgcd", run_name="e2h2_cub_ir50_frozen", dataset="cub", imb_ratio=50, seed=0, epochs=50,
             srd_weight=0.0, bb_lr_scale=0.0, eval_epochs="50"),
        dict(host="simgcd", run_name="e2h2_cub_ir50_trained", dataset="cub", imb_ratio=50, seed=0, epochs=50,
             srd_weight=0.0, bb_lr_scale=1.0, eval_epochs="50"),
    ],
    "tam04_air_controls": [
        # Domain-Shift (FGVC-Aircraft-100, SimGCD 100ep seed 0) killer baselines:
        # 1) Host LR=0.2 (tests Near-Pretrain vs Domain-Shift asymmetry!)
        # 2) Raw-Cal (relational distillation WITHOUT Sigma_W!)
        # 3) L2-SP / Feature Anchor ep0 (direct feature anchoring without Sigma_W!)
        # 4) CloSeR (ECCV 2026 closed-set relational distillation baseline!)
        dict(host="simgcd", run_name="e4_air_simgcd_lr02_tuned", dataset="aircraft", imb_ratio=10, seed=0, epochs=100,
             srd_weight=0.0, bb_lr_scale=0.2),
        dict(host="simgcd", run_name="e4_air_simgcd_raw_cal", dataset="aircraft", imb_ratio=10, seed=0, epochs=100,
             srd_weight=2.0, sowf_mode="raw", sowf_refresh=10, anchor_alpha=0.35, adaptive_srd=True, auto_match_tau=True),
        dict(host="simgcd", run_name="e4_air_simgcd_l2sp_feat", dataset="aircraft", imb_ratio=10, seed=0, epochs=100,
             srd_weight=2.0, sowf_mode="l2sp_feat", sowf_refresh=10, anchor_alpha=1.0, adaptive_srd=True),
        dict(host="simgcd", run_name="e4_air_simgcd_closer", dataset="aircraft", imb_ratio=10, seed=0, epochs=100,
             srd_weight=2.0, sowf_mode="raw", adaptive_srd=True, extra_args=["--closer_teacher"]),
    ],
    "tam10_c100_lr02_s12": [
        # Paired 3-seed Host LR=0.2 on CIFAR-100 IR=50 (s1 & s2 to pair with s0 vs SW-GCD!)
        dict(host="bacon", run_name="e4_c100ir50_s1_bacon_lr02_tuned", dataset="cifar100", imb_ratio=50, seed=1, epochs=100,
             srd_weight=0.0, bb_lr_scale=0.2),
        dict(host="bacon", run_name="e4_c100ir50_s2_bacon_lr02_tuned", dataset="cifar100", imb_ratio=50, seed=2, epochs=100,
             srd_weight=0.0, bb_lr_scale=0.2),
    ],
}


@app.local_entrypoint()
def launch_pack(pack: str) -> None:
    if pack not in PACKS:
        raise ValueError(f"Unknown pack '{pack}'. Choose from {sorted(PACKS)}")
    prep_cache.remote()
    jobs = PACKS[pack]
    print(f"[LAUNCH {pack}] Spawning {len(jobs)} parallel L4 jobs...", flush=True)
    handles = [(j["run_name"], run_e4_job.spawn(j)) for j in jobs]
    for name, h in handles:
        print(f"  [SPAWNED] {name} -> {h.object_id}", flush=True)
    for name, h in handles:
        print(f"  [FINISHED] {name}: {h.get()}", flush=True)
