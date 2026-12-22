"""3-Profile Parallel Modal L4 Suite for IJCAI Steps 2-3 (Dose-Response, Trajectories & CloSeR ECCV'26).

Runs 36 surgical experiments across 3 fresh $30 Modal profiles with pre-cached `bacon-storage` volumes
(est. ~$7-$12 per profile, >$18 safety buffer under $30; finishes in ~60-90 min wall-clock!):

  --pack wsfourplh27 (16 L4 runs + Herbarium-19 ep0 extraction, IN100-LT Near-Pretrain):
      1. BaCon V2 IN100-LT Dose-Response (bb_lr in {1.0, 0.3, 0.1, 0.0} + s1 endpoints, 50 ep, 10-ep .npz)
      2. BaCon V2 IN100-LT Anchor Dose-Response (eta_0 in {0.0, 0.25, 0.50, 0.75, 1.00}, 50 ep, 10-ep .npz)
      3. SimGCD IN100-LT Cross-Host Dose-Response (bb_lr in {1.0, 0.3, 0.1, 0.0} + SW-GCD, 50 ep, 10-ep .npz)
      4. Herbarium-19 DINOv2 ep0 feature extraction + Step-5 D_L kNN regime check (closes 7/7 datasets!)

  --pack wstwoplh27 (12 L4 runs, Aircraft-100 Domain-Shift):
      1. BaCon V2 Aircraft Dose-Response (bb_lr in {1.0, 0.3, 0.1, 0.0} + SW-GCD + s1 endpoints, 60 ep, 10-ep .npz)
      2. SimGCD Aircraft Cross-Host Dose-Response (bb_lr in {1.0, 0.3, 0.1, 0.0} + SW-GCD, 60 ep, 10-ep .npz)

  --pack wstwoplh13 (8 L4 runs, CloSeR ECCV 2026 Head-to-Head + IN100 Step-1 completion):
      1. CloSeR (Stage-1 Closed-Set Teacher on D_L + Stage-2 URD) on BOTH BaCon V2 & SimGCD across:
         IN100-LT (100 ep), CIFAR-100-LT IR=50 (100/200 ep), FGVC-Aircraft (100/200 ep)
      2. BaCon V2 IN100-LT s0 SW-GCD & NO-PLDA (100 ep) to complete local IN100 Step-1 drift table!

Usage:
  MODAL_PROFILE=wsfourplh27 modal run --detach sowf_a6000/modal_ijcai_step23.py::launch_pack --pack wsfourplh27
  MODAL_PROFILE=wstwoplh27  modal run --detach sowf_a6000/modal_ijcai_step23.py::launch_pack --pack wstwoplh27
  MODAL_PROFILE=wstwoplh13  modal run --detach sowf_a6000/modal_ijcai_step23.py::launch_pack --pack wstwoplh13
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Dict, List

import modal

APP_NAME = "sowf-ijcai-step23-l4"
REPO_ROOT = Path(__file__).resolve().parents[1]
REMOTE_REPO = "/root/simgcd"
STORAGE_DIR = "/bacon-storage"
DATA_DIR = f"{STORAGE_DIR}/data"
OUT_ROOT = f"{STORAGE_DIR}/outputs/ijcai_step23"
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
            "build_kaggle_sowf",
        ],
    )
)

storage_volume = modal.Volume.from_name("bacon-storage", create_if_missing=True)


def _detect_data_env() -> Dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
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
    if os.path.isdir(f"{DATA_DIR}/aircraft/fgvc-aircraft-2013b/data/images"):
        env["SIMGCD_AIRCRAFT_ROOT"] = f"{DATA_DIR}/aircraft/fgvc-aircraft-2013b"
    else:
        env["SIMGCD_AIRCRAFT_ROOT"] = f"{DATA_DIR}/aircraft"
    if os.path.isdir(f"{DATA_DIR}/imagenet/train"):
        env["SIMGCD_IMAGENET_ROOT"] = f"{DATA_DIR}/imagenet"
    elif os.path.isdir(f"{DATA_DIR}/imagenet100/train"):
        env["SIMGCD_IMAGENET_ROOT"] = f"{DATA_DIR}/imagenet100"
    else:
        env["SIMGCD_IMAGENET_ROOT"] = f"{DATA_DIR}/imagenet"
    if os.path.isdir(f"{DATA_DIR}/herbarium/small-train") or os.path.isdir(f"{DATA_DIR}/herbarium/train"):
        env["SIMGCD_HERBARIUM_ROOT"] = f"{DATA_DIR}/herbarium"
    else:
        env["SIMGCD_HERBARIUM_ROOT"] = f"{DATA_DIR}/herbarium19"
    return env


@app.function(image=image, volumes={STORAGE_DIR: storage_volume}, cpu=2.0, memory=8192, timeout=1200)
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

    # Extract lightweight 17,205-image IN100-LT tar if uploaded to /data/in100_lt_17k.tar
    in100_tar = f"{DATA_DIR}/in100_lt_17k.tar"
    in100_dir = f"{DATA_DIR}/imagenet"
    if os.path.isfile(in100_tar) and not os.path.isdir(f"{in100_dir}/train"):
        import tarfile, time
        t0 = time.time()
        os.makedirs(in100_dir, exist_ok=True)
        print(f"  [EXTRACT] Extracting {in100_tar} -> {in100_dir} ...", flush=True)
        with tarfile.open(in100_tar, "r") as tf:
            tf.extractall(in100_dir)
        print(f"  [EXTRACT DONE] {in100_dir} ready in {time.time() - t0:.1f}s", flush=True)

    env = _detect_data_env()
    for k in ("SIMGCD_IMAGENET_ROOT", "SIMGCD_CIFAR100_ROOT", "SIMGCD_AIRCRAFT_ROOT", "SIMGCD_HERBARIUM_ROOT", "SIMGCD_DINO_WEIGHTS"):
        v = env.get(k, "(unset)")
        print(f"  [ENV] {k}={v} (exists={os.path.exists(v)})", flush=True)
    storage_volume.commit()
    return "OK"


@app.function(image=image, gpu="L4", volumes={STORAGE_DIR: storage_volume}, cpu=4.0, memory=16384, timeout=1800)
def extract_herb19_ep0() -> str:
    """Extract DINOv2 ViT-B/14 ep0 features for Herbarium-19 (683 natural LT species) + Step-5 D_L kNN check."""
    import json
    import sys
    import time
    from argparse import Namespace
    from copy import deepcopy
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    storage_volume.reload()
    out_p = Path(OUT_ROOT) / "herb19_ep0_dinov2.npz"
    env = _detect_data_env()
    for k, v in env.items():
        os.environ[k] = v
    os.chdir(REMOTE_REPO)
    sys.path.insert(0, REMOTE_REPO)

    from backbone_adapter import load_backbone
    from data.augmentations import get_transform
    from data.get_datasets import get_class_splits, get_datasets
    from sowf_a6000.train_simgcd_killtest import _DictRemap

    t0 = time.time()
    s_args = Namespace(
        dataset_name="herbarium_19", prop_train_labels=0.5, seed=0,
        imb_ratio=None, use_ssb_splits=True, image_size=224, interpolation=3, crop_pct=0.875,
    )
    train_tf, test_tf = get_transform("imagenet", image_size=224, args=s_args)
    s_args = get_class_splits(s_args)
    K, C = len(s_args.train_classes), len(s_args.train_classes) + len(s_args.unlabeled_classes)
    train_ds, test_ds, unl_test_ds, datasets = get_datasets("herbarium_19", train_tf, test_tf, s_args)
    remap = _DictRemap({int(cls): i for i, cls in enumerate(list(s_args.train_classes) + list(s_args.unlabeled_classes))})
    for ds in (train_ds.labelled_dataset, train_ds.unlabelled_dataset, test_ds, unl_test_ds, datasets["train_labelled"]):
        if ds is not None:
            ds.target_transform = remap
    lab_test_ds = deepcopy(datasets["train_labelled"])
    lab_test_ds.transform = test_tf

    dev = torch.device("cuda")
    bb = load_backbone("dinov2_vitb14", pretrained=True).to(dev).eval()

    @torch.no_grad()
    def _ext(ds):
        ld = DataLoader(ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)
        fs, ys = [], []
        for b in ld:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                c = bb(b[0].to(dev, non_blocking=True))
            fs.append(F.normalize(c.float(), dim=-1).cpu().numpy())
            ys.append(np.asarray(b[1].cpu() if torch.is_tensor(b[1]) else b[1], dtype=np.int64).reshape(-1))
        return np.concatenate(fs, axis=0).astype(np.float16), np.concatenate(ys, axis=0).astype(np.int64)

    xl, yl = _ext(lab_test_ds)
    xu, yu = _ext(unl_test_ds)
    xt, yt = _ext(test_ds)
    np.savez_compressed(out_p, x_lab=xl, y_lab=yl, x_du=xu, y_du=yu, x_test=xt, y_test=yt, num_known=np.int64(K), num_classes=np.int64(C))

    # Step-5 LOO 1-NN & 5-NN on D_L ONLY
    xlt = torch.as_tensor(xl.astype(np.float32), device=dev)
    sim = xlt @ xlt.T
    sim.fill_diagonal_(-2.0)
    top1 = sim.argmax(dim=1).cpu().numpy()
    loo_1nn = 100.0 * float((yl[top1] == yl).mean())
    top5 = torch.topk(sim, k=5, dim=1).indices.cpu().numpy()
    ok5 = [int(np.bincount(yl[r]).argmax()) == yl[i] for i, r in enumerate(top5)]
    loo_5nn = 100.0 * float(np.mean(ok5))
    info = {"dataset": "herbarium_19", "N_L": int(len(yl)), "K": K, "C": C, "dl_loo_1nn": round(loo_1nn, 2), "dl_loo_5nn": round(loo_5nn, 2), "sec": round(time.time() - t0, 1)}
    (Path(OUT_ROOT) / "herb19_ep0_step5.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"[HERB19 EP0 DONE] {info}", flush=True)
    storage_volume.commit()
    return json.dumps(info)


@app.function(image=image, gpu="L4", volumes={STORAGE_DIR: storage_volume}, cpu=4.0, memory=16384, timeout=4 * 3600)
def run_job(job: Dict) -> str:
    storage_volume.reload()
    run_name = str(job["run_name"])
    run_dir = Path(OUT_ROOT) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "summary.json").is_file() and not job.get("overwrite", False):
        print(f"[SKIP DONE] {run_name} already exists.", flush=True)
        return f"SKIP: {run_name}"

    env = _detect_data_env()
    trainer = str(job["trainer"])
    cmd = ["python", "-u", trainer, "--run_name", run_name, "--out_root", OUT_ROOT] + list(job["flags"])
    print(f"[MODAL L4] Launching {run_name}:\n  " + " ".join(cmd), flush=True)
    log_path = run_dir / "run.log"
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, cwd=REMOTE_REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            lf.write(line)
            if any(k in line for k in ("[MILESTONE", "[DONE]", "[CloSeR Stage-1")):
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


BAC = "sowf_a6000/train_bacon_killtest.py"
SIM = "sowf_a6000/train_simgcd_killtest.py"
BACON_V2 = [
    "--dist_power", "1.1", "--memax_weight", "1.0", "--cl_warmup", "1",
    "--known_sampling_power", "0.8", "--novel_sampling_power", "0.5",
    "--weight_decay", "5e-5", "--freq_mode", "kmeans", "--freq_ema", "0.5",
]


def _j(trainer: str, run_name: str, flags: List[str]) -> Dict:
    return {"trainer": trainer, "run_name": run_name, "flags": flags}


PACKS: Dict[str, List[Dict]] = {
    # Pack A -> wsfourplh27 (16 L4 runs, IN100-LT Step 2-3 Dose-Response + Anchor eta_0 + Cross-host SimGCD)
    "wsfourplh27": [
        # BaCon V2 IN100-LT bb_lr dose-response s0 (4 runs) + s1 endpoints (2 runs)
        *[_j(BAC, f"dr_bacon_in100_s0_50ep_{tag}", BACON_V2 + [
            "--dataset", "imagenet_100", "--seed", "0", "--epochs", "50", "--batch_size", "128", "--num_workers", "4",
            "--bb_lr_scale", s, "--srd_weight", "0.0", "--eval_epochs", "10,20,30,40,50", "--dump_milestone_npz",
        ]) for s, tag in (("1.0", "lr10"), ("0.3", "lr03"), ("0.1", "lr01"), ("0.0", "lr00"))],
        *[_j(BAC, f"dr_bacon_in100_s1_50ep_{tag}", BACON_V2 + [
            "--dataset", "imagenet_100", "--seed", "1", "--epochs", "50", "--batch_size", "128", "--num_workers", "4",
            "--bb_lr_scale", s, "--srd_weight", "0.0", "--eval_epochs", "10,20,30,40,50", "--dump_milestone_npz",
        ]) for s, tag in (("1.0", "lr10"), ("0.0", "lr00"))],
        # BaCon V2 IN100-LT anchor eta_0 dose-response (5 runs)
        *[_j(BAC, f"dr_bacon_in100_s0_50ep_sw_{tag}", BACON_V2 + [
            "--dataset", "imagenet_100", "--seed", "0", "--epochs", "50", "--batch_size", "128", "--num_workers", "4",
            "--srd_weight", "2.0", "--sowf_mode", "wiener", "--sowf_refresh", "10", "--anchor_alpha", a, "--adaptive_srd",
            "--eval_epochs", "10,20,30,40,50", "--dump_milestone_npz",
        ]) for a, tag in (("0.00", "a00"), ("0.25", "a25"), ("0.50", "a50"), ("0.75", "a75"), ("1.00", "a100"))],
        # SimGCD IN100-LT Cross-Host P3 dose-response + SW-GCD trajectory (5 runs)
        *[_j(SIM, f"dr_simgcd_in100_s0_50ep_{tag}", [
            "--dataset", "imagenet_100", "--seed", "0", "--epochs", "50", "--batch_size", "128", "--num_workers", "4",
            "--bb_lr_scale", s, "--srd_weight", "0.0", "--eval_epochs", "10,20,30,40,50", "--dump_milestone_npz",
        ]) for s, tag in (("1.0", "lr10"), ("0.3", "lr03"), ("0.1", "lr01"), ("0.0", "lr00"))],
        _j(SIM, "dr_simgcd_in100_s0_50ep_swgcd", [
            "--dataset", "imagenet_100", "--seed", "0", "--epochs", "50", "--batch_size", "128", "--num_workers", "4",
            "--srd_weight", "2.0", "--sowf_mode", "wiener", "--sowf_refresh", "0", "--anchor_alpha", "1.00", "--adaptive_srd",
            "--eval_epochs", "10,20,30,40,50", "--dump_milestone_npz",
        ]),
    ],
    # Pack B -> wstwoplh27 (12 L4 runs, Aircraft-100 Domain-Shift Step 2-3 Dose-Response + Trajectories)
    "wstwoplh27": [
        # BaCon V2 Aircraft bb_lr dose-response s0 (4 runs) + SW-GCD (1 run) + s1 endpoints (2 runs)
        *[_j(BAC, f"dr_bacon_air_s0_60ep_{tag}", BACON_V2 + [
            "--dataset", "aircraft", "--imb_ratio", "10", "--seed", "0", "--epochs", "60", "--batch_size", "128", "--num_workers", "4",
            "--bb_lr_scale", s, "--srd_weight", "0.0", "--eval_epochs", "10,20,30,40,50,60", "--dump_milestone_npz",
        ]) for s, tag in (("1.0", "lr10"), ("0.3", "lr03"), ("0.1", "lr01"), ("0.0", "lr00"))],
        _j(BAC, "dr_bacon_air_s0_60ep_swgcd", BACON_V2 + [
            "--dataset", "aircraft", "--imb_ratio", "10", "--seed", "0", "--epochs", "60", "--batch_size", "128", "--num_workers", "4",
            "--srd_weight", "2.0", "--sowf_mode", "dual_pow", "--sowf_refresh", "10", "--anchor_alpha", "0.00", "--adaptive_srd",
            "--eval_epochs", "10,20,30,40,50,60", "--dump_milestone_npz",
        ]),
        *[_j(BAC, f"dr_bacon_air_s1_60ep_{tag}", BACON_V2 + [
            "--dataset", "aircraft", "--imb_ratio", "10", "--seed", "1", "--epochs", "60", "--batch_size", "128", "--num_workers", "4",
            "--bb_lr_scale", s, "--srd_weight", "0.0", "--eval_epochs", "10,20,30,40,50,60", "--dump_milestone_npz",
        ]) for s, tag in (("1.0", "lr10"), ("0.0", "lr00"))],
        # SimGCD Aircraft Cross-Host P3 dose-response + SW-GCD trajectory (5 runs)
        *[_j(SIM, f"dr_simgcd_air_s0_60ep_{tag}", [
            "--dataset", "aircraft", "--imb_ratio", "10", "--seed", "0", "--epochs", "60", "--batch_size", "128", "--num_workers", "4",
            "--bb_lr_scale", s, "--srd_weight", "0.0", "--eval_epochs", "10,20,30,40,50,60", "--dump_milestone_npz",
        ]) for s, tag in (("1.0", "lr10"), ("0.3", "lr03"), ("0.1", "lr01"), ("0.0", "lr00"))],
        _j(SIM, "dr_simgcd_air_s0_60ep_swgcd", [
            "--dataset", "aircraft", "--imb_ratio", "10", "--seed", "0", "--epochs", "60", "--batch_size", "128", "--num_workers", "4",
            "--srd_weight", "2.0", "--sowf_mode", "dual_pow", "--sowf_refresh", "10", "--anchor_alpha", "0.00",
            "--eval_epochs", "10,20,30,40,50,60", "--dump_milestone_npz",
        ]),
    ],
    # Pack C -> wstwoplh13 (8 L4 runs, CloSeR ECCV 2026 Head-to-Head + IN100 Step-1 completion)
    "wstwoplh13": [
        _j(BAC, "closer_bacon_v2_in100_s0_100ep", BACON_V2 + [
            "--dataset", "imagenet_100", "--seed", "0", "--epochs", "100", "--batch_size", "128", "--num_workers", "4",
            "--srd_weight", "2.0", "--closer_teacher", "--closer_epochs", "20", "--eval_epochs", "25,50,100",
        ]),
        _j(SIM, "closer_simgcd_in100_s0_100ep", [
            "--dataset", "imagenet_100", "--seed", "0", "--epochs", "100", "--batch_size", "128", "--num_workers", "4",
            "--srd_weight", "2.0", "--closer_teacher", "--closer_epochs", "20", "--eval_epochs", "25,50,100",
        ]),
        _j(BAC, "closer_bacon_v2_c100_ir50_s0_100ep", BACON_V2 + [
            "--dataset", "cifar100", "--imb_ratio", "50", "--seed", "0", "--epochs", "100", "--batch_size", "128", "--num_workers", "4",
            "--srd_weight", "2.0", "--closer_teacher", "--closer_epochs", "20", "--eval_epochs", "30,60,100",
        ]),
        _j(SIM, "closer_simgcd_c100_ir50_s0_200ep", [
            "--dataset", "cifar100", "--imb_ratio", "50", "--seed", "0", "--epochs", "200", "--batch_size", "128", "--num_workers", "4",
            "--srd_weight", "2.0", "--closer_teacher", "--closer_epochs", "20", "--eval_epochs", "30,60,100,200",
        ]),
        _j(BAC, "closer_bacon_v2_air_s0_100ep", BACON_V2 + [
            "--dataset", "aircraft", "--imb_ratio", "10", "--seed", "0", "--epochs", "100", "--batch_size", "128", "--num_workers", "4",
            "--srd_weight", "2.0", "--closer_teacher", "--closer_epochs", "20", "--eval_epochs", "30,60,100",
        ]),
        _j(SIM, "closer_simgcd_air_s0_200ep", [
            "--dataset", "aircraft", "--imb_ratio", "10", "--seed", "0", "--epochs", "200", "--batch_size", "128", "--num_workers", "4",
            "--srd_weight", "2.0", "--closer_teacher", "--closer_epochs", "20", "--eval_epochs", "30,60,100,200",
        ]),
        # Complete IN100-LT Step-1 local drift .npz (BaCon V2 SW-GCD & NO-PLDA 100 ep)
        _j(BAC, "bacon_v2_in100_s0_100ep_swgcd_t0w", BACON_V2 + [
            "--dataset", "imagenet_100", "--seed", "0", "--epochs", "100", "--batch_size", "128", "--num_workers", "4",
            "--srd_weight", "2.0", "--sowf_mode", "wiener", "--sowf_refresh", "0", "--anchor_alpha", "1.00",
            "--adaptive_srd", "--eval_epochs", "25,50,100",
        ]),
        _j(BAC, "bacon_v2_in100_s0_100ep_noplda_t0", BACON_V2 + [
            "--dataset", "imagenet_100", "--seed", "0", "--epochs", "100", "--batch_size", "128", "--num_workers", "4",
            "--srd_weight", "2.0", "--sowf_mode", "raw", "--sowf_refresh", "0", "--anchor_alpha", "1.00",
            "--adaptive_srd", "--auto_match_tau", "--eval_epochs", "25,50,100",
        ]),
    ],
}


@app.local_entrypoint()
def launch_pack(pack: str = "wsfourplh27"):
    if pack == "in100_all":
        jobs = list(PACKS["wsfourplh27"]) + [
            j for j in PACKS["wstwoplh13"] if "imagenet_100" in j["flags"]
        ]
    elif pack == "in100_16x50":
        jobs = list(PACKS["wsfourplh27"])
    elif pack == "in100_4x100":
        jobs = [j for j in PACKS["wstwoplh13"] if "imagenet_100" in j["flags"]]
    elif pack in PACKS:
        jobs = PACKS[pack]
    else:
        raise ValueError(f"Unknown pack '{pack}'. Choose from {list(PACKS.keys()) + ['in100_all', 'in100_16x50', 'in100_4x100']}")
    print(f"[LAUNCH] pack={pack} ({len(jobs)} parallel L4 jobs)", flush=True)
    prep_cache.remote()
    handles = []
    if pack == "wsfourplh27":
        handles.append(("herb19_ep0", extract_herb19_ep0.spawn()))
    for j in jobs:
        handles.append((j["run_name"], run_job.spawn(j)))
    print(f"[SPAWNED] {len(handles)} detached L4 jobs for pack '{pack}'. Waiting for completion...", flush=True)
    ok, fail = 0, 0
    for name, h in handles:
        try:
            res = h.get()
            print(f"  [OK] {name} -> {res}", flush=True)
            ok += 1
        except Exception as exc:
            print(f"  [FAIL] {name} -> {exc}", flush=True)
            fail += 1
    print(f"[PACK DONE] {pack}: ok={ok}, fail={fail}", flush=True)
