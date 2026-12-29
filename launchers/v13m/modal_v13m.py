"""Modal L4: early look at ImageNet-100-LT before the Kaggle runs of step 13. Seed 0, three runs that stop at epoch 60 of 100:
  bacon = BaCon, pt9_w30l = the locked model, pt11_free = the locked model + --pe_free 5 (the repair that worked on CIFAR-100-LT).
Put this file next to worktree_v8 (from 01_make_worktree.py) and cache_images.py. Only one account, never above 30 USD spent in the month.
  modal run          modal_v13m.py::check      what the volume holds; CPU, cents
  modal run          modal_v13m.py::prep       only if check says imagenet100: False. CPU, downloads the public Kaggle dataset and keeps the 17205 images that are used
  modal run --detach modal_v13m.py::launch     the three runs side by side, about 1.6 h each
  modal app logs <app id>                      the log, live
  modal volume get bacon-storage outputs/v13m ./runs_v13m
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO, STORE = "/root/simgcd", "/bacon-storage"
DATA, OUT, HUB = f"{STORE}/data", f"{STORE}/outputs/v13m", f"{STORE}/torch-cache"
KAGGLE = "minhtmnguyntrn/imagenet100-cmc"  # the source of the earlier Kaggle runs
CAP_MIN = 125  # a run is killed after this many minutes (cost cap)

app = modal.App("prototail-v13m")
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "curl", "unzip", "libgl1", "libglib2.0-0")
    .pip_install("loguru", "numpy<2", "pandas", "scikit-learn", "scipy", "tqdm", "pillow", "torch", "torchvision")
    .add_local_dir(str(HERE / "worktree_v8"), remote_path=REPO,
                   ignore=["dev_outputs", "__pycache__", ".git", "venv", ".venv", "outputs", "kaggle_out", "claude", "log", "*.pth", "*.npz"])
    .add_local_file(str(HERE / "cache_images.py"), "/root/cache_images.py")
)
volume = modal.Volume.from_name("bacon-storage", create_if_missing=False)

PE = ("--pe_weight 0.6 --pe_refresh 10 --pe_dims 128 --pe_tau 0.1 --pe_pull ood --pe_multi --pe_space raw --pe_novel_slots 2 --pe_start 30 --pe_ramp 10 --pe_lab 0.35").split()
ARMS = {"bacon": [], "pt9_w30l": PE + ["--dump_milestone_npz"], "pt11_free": PE + ["--pe_free", "5", "--dump_milestone_npz"]}


def command(arm, seed=0):
    """Same command as kernels 2-4 and 13-14 of step 13, plus --stop_epoch 60 for every run."""
    return ("python -u sowf_a6000/train_bacon_v8.py --run_name v13m_in100_s%d_100ep_%s --dataset imagenet_100 --seed %d --epochs 100 --batch_size 128 --num_workers 4 "
            "--dist_power 1.1 --memax_weight 1.0 --cl_warmup 1 --known_sampling_power 0.8 --novel_sampling_power 0.5 --freq_mode kmeans --freq_ema 0.5 --srd_weight 0.0 "
            "--sowf_mode wiener --sowf_beta 0.20 --sowf_refresh 0 --anchor_alpha 1.0 --srd_tau_s 0.15 --srd_tau_t 0.10 --adaptive_srd --bia_lambda 0.0 "
            "--eval_epochs 30,40,50,60,100 --out_root %s" % (seed, arm, seed, OUT)).split() + ARMS[arm] + ["--stop_epoch", "60"]


FIND = """
import sys, os
sys.path.insert(0, '.')
from data.imagenet import resolve_imagenet100_split_txts
from data.LT_dataset import LT_Dataset
r = sys.argv[1]
p = [x for t in resolve_imagenet100_split_txts(r) for x in LT_Dataset(root=r, txt=t).img_path]
print('FOUND', sum(os.path.isfile(x) for x in p), len(p))
"""


def in100_root():
    """The first folder of the volume that holds all 17205 images of the two lists, or None."""
    for d in (f"{DATA}/imagenet", f"{DATA}/imagenet100", f"{DATA}/imagenet100_256"):
        if os.path.isdir(d):
            r = subprocess.run([sys.executable, "-c", FIND, d], cwd=REPO, capture_output=True, text=True)
            line = [x.split() for x in r.stdout.splitlines() if x.startswith("FOUND")]
            print(d, line or r.stderr[-300:], flush=True)
            if line and line[0][1] == line[0][2] == "17205":
                return d
    return None


@app.function(image=image, volumes={STORE: volume}, cpu=2.0, memory=4096, timeout=20 * 60)
def check_volume():
    h = f"{HUB}/hub"
    return {"imagenet100": bool(in100_root()), "dinov2_repo": os.path.isfile(f"{h}/facebookresearch_dinov2_main/hubconf.py"),
            "dinov2_weights": os.path.isfile(f"{h}/checkpoints/dinov2_vitb14_pretrain.pth"), "runs": sorted(os.listdir(OUT)) if os.path.isdir(OUT) else []}


@app.function(image=image, volumes={STORE: volume}, cpu=8.0, memory=16384, timeout=120 * 60)
def prep_volume():
    if in100_root():
        return "nothing to do"
    t0, z = time.time(), "/tmp/in100.zip"
    if os.path.isfile(f"{STORE}/in100.zip"):  # put there by hand if the direct download is refused
        shutil.copyfile(f"{STORE}/in100.zip", z)
    else:
        subprocess.run(["curl", "-sSL", "--fail", "--retry", "3", "-o", z, f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE}"], check=True)
    print(f"downloaded {os.path.getsize(z) / 1e9:.1f} GB in {(time.time() - t0) / 60:.0f} min", flush=True)
    subprocess.run(["unzip", "-q", z, "-d", "/tmp/input"], check=True)
    os.remove(z)
    subprocess.run([sys.executable, "-u", "/root/cache_images.py", "--set", "in100", "--input", "/tmp/input", "--store", "/tmp/store", "--work", REPO], check=True)
    dst = f"{DATA}/imagenet100_256"
    shutil.copytree("/tmp/store/data/imagenet", dst, dirs_exist_ok=True)  # follows links, so the volume holds real files
    volume.commit()
    assert in100_root() == dst, "the images on the volume are not complete"
    return f"ready: {dst}, {(time.time() - t0) / 60:.0f} min"


@app.function(image=image, gpu="L4", volumes={STORE: volume}, cpu=4.0, memory=16384, timeout=(CAP_MIN + 15) * 60, retries=0, max_containers=3)
def run_one(arm, seed):
    volume.reload()
    c = command(arm, seed)
    name = c[c.index("--run_name") + 1]
    d, root, h = Path(OUT) / name, in100_root(), f"{HUB}/hub"
    if (d / "partial.json").is_file():
        return f"SKIP {name}: already done"
    assert root, "ImageNet-100 is not on this volume: run prep first"
    env = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", TORCH_HOME=HUB, SIMGCD_IMAGENET_ROOT=root,
               SIMGCD_DINO_REPO=f"{h}/facebookresearch_dinov2_main", SIMGCD_DINO_WEIGHTS=f"{h}/checkpoints/dinov2_vitb14_pretrain.pth")
    assert os.path.isfile(env["SIMGCD_DINO_WEIGHTS"]) and os.path.isfile(env["SIMGCD_DINO_REPO"] + "/hubconf.py"), "DINOv2 is not on this volume"
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(d / "run.log", "w", encoding="utf-8") as lf:
        p = subprocess.Popen(c, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            print(f"[{arm} s{seed}] {line}", end="", flush=True)
            lf.write(line)
            if time.time() - t0 > 60 * CAP_MIN:
                p.kill()
                lf.write(f"[STOPPED] time limit of {CAP_MIN} min reached\n")
                print(f"[{arm}] [STOPPED] time limit", flush=True)
                break
            if "[MILESTONE" in line:
                lf.flush()
                volume.commit()
        rc = p.wait()
    for f in d.glob("ep*_features.npz") if (d / "stop_features.npz").is_file() else []:
        f.unlink()  # stop_features.npz holds the same features
    volume.commit()
    if rc or not (d / "partial.json").is_file():
        raise RuntimeError(f"{name} failed with code {rc}")
    return f"DONE {name} {(time.time() - t0) / 60:.0f} min"


@app.local_entrypoint()
def check():
    print(json.dumps(check_volume.remote(), indent=1))


@app.local_entrypoint()
def prep():
    print(prep_volume.remote())


@app.local_entrypoint()
def launch(arms: str = "bacon,pt9_w30l,pt11_free", seed: int = 0):
    for a in arms.split(","):
        assert a in ARMS, a
        print("[SPAWNED]", a, "seed", seed, run_one.spawn(a, seed).object_id, flush=True)
