"""Modal L4 launcher for the ProtoTail v8 pilot. Same image, volume and data layout as sowf_a6000/modal_bacon_v2.py.
Put this file next to worktree_v8. NOTHING here may be started before Tam says yes to the GPU step.
  modal run          modal_v8.py::launch --pack smoke          (1 epoch, waits for the end)
  modal run --detach modal_v8.py::launch --pack pilot --pull all   (3 runs of 100 epochs; all or novel, as chosen in step 2)
  modal volume get bacon-storage outputs/v8_modal ./runs_v8       (download)
Packs after the pilot has passed, not before: c100, ablate.
"""
import os
import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REMOTE_REPO, STORE = "/root/simgcd", "/bacon-storage"
DATA, OUT_ROOT, HUB = f"{STORE}/data", f"{STORE}/outputs/v8_modal", f"{STORE}/torch-cache"

app = modal.App("prototail-v8-l4")
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "libgl1", "libglib2.0-0")
    .pip_install("loguru", "numpy<2", "pandas", "scikit-learn", "scipy", "tqdm", "pillow", "torch", "torchvision")
    .add_local_dir(str(HERE / "worktree_v8"), remote_path=REMOTE_REPO,
                   ignore=["dev_outputs", "__pycache__", ".git", "venv", ".venv", "outputs", "kaggle_out", "claude", "log", "*.pth", "*.npz"])
)
volume = modal.Volume.from_name("bacon-storage", create_if_missing=False)

AIR = dict(dataset="aircraft", imb_ratio=10, srd_weight=2.0, sowf_mode="dual_pow", sowf_refresh=10, anchor_alpha=0.0)
C100 = dict(dataset="cifar100", imb_ratio=50, srd_weight=2.0, sowf_mode="wiener", sowf_refresh=0, anchor_alpha=1.0)
PACKS = {
    "smoke": [dict(AIR, run_name="v8_smoke_air_s0_1ep", seed=0, epochs=1, eval_epochs="1")],
    "pilot": [dict(AIR, run_name=f"v8_air_s{s}_100ep_pe06", seed=s) for s in (0, 1, 2)],
    "c100": [dict(C100, run_name=f"v8_c100_ir50_s{s}_100ep_pe06", seed=s) for s in (1, 2)],
    "ablate": [dict(AIR, run_name=f"v8_air_s{s}_100ep_pe06_{t}", seed=s, extra=[f]) for s in (0, 1, 2)
               for t, f in (("nocal", "--pe_no_calibrate"), ("noopen", "--pe_no_open"))],
}


def command(j):
    return ["python", "-u", "sowf_a6000/train_bacon_v8.py", "--run_name", j["run_name"], "--dataset", j["dataset"], "--imb_ratio", str(j["imb_ratio"]),
            "--seed", str(j["seed"]), "--epochs", str(j.get("epochs", 100)), "--batch_size", "128", "--num_workers", "4",
            "--dist_power", "1.1", "--memax_weight", "1.0", "--cl_warmup", "1", "--known_sampling_power", "0.8", "--novel_sampling_power", "0.5",
            "--freq_mode", "kmeans", "--freq_ema", "0.5", "--srd_weight", str(j["srd_weight"]), "--sowf_mode", j["sowf_mode"], "--sowf_beta", "0.20",
            "--sowf_refresh", str(j["sowf_refresh"]), "--anchor_alpha", str(j["anchor_alpha"]), "--srd_tau_s", "0.15", "--srd_tau_t", "0.10",
            "--adaptive_srd", "--bia_lambda", "0.0", "--eval_epochs", j.get("eval_epochs", "30,60,100"),
            "--pe_weight", "0.6", "--pe_refresh", "10", "--pe_dims", "128", "--pe_tau", "0.1", "--out_root", OUT_ROOT] + j.get("extra", [])


def data_env():
    env = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", TORCH_HOME=HUB)
    repo, w = f"{HUB}/hub/facebookresearch_dinov2_main", f"{HUB}/hub/checkpoints/dinov2_vitb14_pretrain.pth"
    assert os.path.isfile(f"{repo}/hubconf.py") and os.path.isfile(w), "DINOv2 cache is not on this volume: wrong Modal account?"
    env["SIMGCD_DINO_REPO"], env["SIMGCD_DINO_WEIGHTS"] = repo, w
    a = f"{DATA}/aircraft/fgvc-aircraft-2013b"
    env["SIMGCD_AIRCRAFT_ROOT"] = a if os.path.isdir(f"{a}/data/images") else f"{DATA}/aircraft"
    env["SIMGCD_CIFAR100_ROOT"] = f"{DATA}/cifar100"
    return env


@app.function(image=image, gpu="L4", volumes={STORE: volume}, cpu=4.0, memory=16384, timeout=3 * 3600, retries=0, max_containers=3)
def run_job(j):
    volume.reload()
    d = Path(OUT_ROOT) / j["run_name"]
    if (d / "summary.json").is_file():
        return f"SKIP {j['run_name']}: already done"
    env = data_env()
    if j["dataset"] == "aircraft":
        assert os.path.isdir(env["SIMGCD_AIRCRAFT_ROOT"] + "/data/images"), "Aircraft images are not on this volume: wrong Modal account?"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "run.log", "w", encoding="utf-8") as lf:
        p = subprocess.Popen(command(j), cwd=REMOTE_REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            print(line, end="", flush=True)
            lf.write(line)
            if "[MILESTONE" in line:
                lf.flush()
                volume.commit()
        rc = p.wait()
    volume.commit()
    if rc:
        raise RuntimeError(f"{j['run_name']} failed with code {rc}")
    return f"DONE {j['run_name']}"


@app.local_entrypoint()
def launch(pack: str = "smoke", pull: str = "all"):
    assert pull in ("all", "novel")
    jobs = [dict(j, run_name=f"{j['run_name']}_{pull}", extra=j.get("extra", []) + ["--pe_pull", pull]) for j in PACKS[pack]]
    if pack == "smoke":
        print(run_job.remote(jobs[0]))
        return
    for j in jobs:
        print("[SPAWNED]", j["run_name"], run_job.spawn(j).object_id, flush=True)
