"""Step 14 on Modal L4, made for machines that Modal takes away in the middle of a run (preemption).
How a run survives: the trainer writes last.pt after every 5 epochs (--ckpt_every 5), this file commits it to the volume at once, Modal starts the same run again by itself
on another machine, and the trainer finds last.pt and goes on from there. At most 5 epochs are lost (about 6 minutes on ImageNet-100-LT), not the run.
There is no best.pt: picking the best epoch would need Test or Novel labels. Every table uses the last epoch, so only the newest checkpoint matters.

ImageNet-100-LT, CIFAR-100-LT, Aircraft, CUB, Cars and Herbarium 19 (the 200-epoch runs), hosts BaCon and SimGCD. SelEx stays on Kaggle.
PowerShell: a list with commas must stand in quotes, "in100,c100".
Put this file next to worktree_v8, modal_v8.py, kaggle_v14.py and cache_images.py. Never above 30 USD spent in the month on one account.
  modal run          modal_v14.py::check                                      which data the volume of this account holds; CPU, cents
  modal run          modal_v14.py::prep --sets "in100,c100"                   downloads what is missing (in100, c100, air, herb, dino = the DINO ViT-B/16 backbone); CPU, cents
  modal run          modal_v14.py::drill [--run v14_smoke_herb_s0_2ep_simgcd or v14_smoke_c100ir100_s0_2ep_dino1] 2 epochs, killed on purpose after epoch 1, must go on by itself; about 0.3 USD
  modal run          modal_v14.py::launch --kernels 1 --budget 6 --dry        prints the runs, the commands and the estimated cost
  modal run --detach modal_v14.py::launch --kernels 1 --budget 6              starts them (--detach: they go on when the laptop is off)
  modal run          modal_v14.py::status                                     epoch, minutes and restarts of every run
  modal run          modal_v14.py::fetch --dst runs_r14/modal                 downloads the finished runs
If a run stopped for good, the same launch command goes on from its last checkpoint; finished runs are skipped.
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
DATA, OUT, HUB = f"{STORE}/data", f"{STORE}/outputs/v14_modal", f"{STORE}/torch-cache"
KAGGLE = {"in100": "minhtmnguyntrn/imagenet100-cmc", "herb": "parkjohnychae/herbarium-2019"}
HERB_IMAGES = 34225
EVERY = 5  # epochs between two checkpoints
USD_HOUR = 1.25  # L4 + 4 CPU + 16 GB, from the bill of v13m (6.51 USD for about 5.3 hours)
KEEP = ("run.log", "summary.json", "attempts.json", "epoch_curve.csv", "final_features.npz")

app = modal.App("prototail-v14")
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "curl", "unzip", "libgl1", "libglib2.0-0")
    .pip_install("loguru", "numpy<2", "pandas", "scikit-learn", "scipy", "tqdm", "pillow", "torch", "torchvision")
    .add_local_dir(str(HERE / "worktree_v8"), remote_path=REPO,
                   ignore=["dev_outputs", "__pycache__", ".git", "venv", ".venv", "outputs", "kaggle_out", "claude", "log", "*.pth", "*.npz"])
    .add_local_file(str(HERE / "cache_images.py"), "/root/cache_images.py")
)
volume = modal.Volume.from_name("bacon-storage", create_if_missing=False)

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
    for d in (f"{DATA}/imagenet100_256", f"{DATA}/imagenet", f"{DATA}/imagenet100"):
        if os.path.isdir(d):
            r = subprocess.run([sys.executable, "-c", FIND, d], cwd=REPO, capture_output=True, text=True)
            line = [x.split() for x in r.stdout.splitlines() if x.startswith("FOUND")]
            if line and line[0][1] == line[0][2] == "17205":
                return d
    return None


def have(t):
    """Is this set complete enough on the volume? Returns its folder or None."""
    if t == "in100":
        return in100_root()
    if t == "herb":  # one file, already resized; every machine unpacks it to its own disk
        return f"{DATA}/herbarium_256.tar" if os.path.isfile(f"{DATA}/herbarium_256.tar") else None
    if t == "dino":  # DINO ViT-B/16, the backbone of the published tables: a model, handled like a set
        h = f"{HUB}/hub"
        return h if os.path.isfile(f"{h}/facebookresearch_dino_main/hubconf.py") and os.path.isfile(f"{h}/checkpoints/dino_vitbase16_pretrain.pth") else None
    if t == "c100":
        return f"{DATA}/cifar100" if os.path.isfile(f"{DATA}/cifar100/cifar-100-python/train") else None
    if t == "air":
        return next((r for r in (f"{DATA}/aircraft/fgvc-aircraft-2013b", f"{DATA}/aircraft") if os.path.isdir(f"{r}/data/images")), None)
    if t == "cub":
        return next((r for r in (f"{DATA}/cub", DATA) if os.path.isfile(f"{r}/CUB_200_2011/images.txt")), None)
    return f"{DATA}/cars" if os.path.isdir(f"{DATA}/cars") and os.listdir(f"{DATA}/cars") else None


SETS = {"imagenet_100": ("in100", "SIMGCD_IMAGENET_ROOT"), "cifar100": ("c100", "SIMGCD_CIFAR100_ROOT"), "aircraft": ("air", "SIMGCD_AIRCRAFT_ROOT"),
        "cub": ("cub", "SIMGCD_CUB_ROOT"), "scars": ("cars", "SIMGCD_SCARS_ROOT"), "herbarium_19": ("herb", "SIMGCD_HERBARIUM_ROOT")}


def unpack_herb(tar, d="/tmp/herb", want=HERB_IMAGES):
    """34225 small files are slow to read from the volume, so they go to the machine's own disk first."""
    if not os.path.isfile(f"{d}/ok"):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        t0 = time.time()
        subprocess.run(["tar", "-xf", tar, "-C", d], check=True)
        n = sum(len(f) for _, _, f in os.walk(f"{d}/herbarium/small-train"))
        assert n == want, f"Herbarium: {n} images unpacked, expected {want}"
        Path(f"{d}/ok").touch()
        print(f"[DATA] Herbarium unpacked, {n} images, {time.time() - t0:.0f} s", flush=True)
    return f"{d}/herbarium"


def slim(d):
    """Herbarium: Test is D_U, so the second copy in the feature file is dropped (as in the Kaggle kernels; score_mng.py knows)."""
    import numpy as np
    f = d / "final_features.npz"
    with np.load(f) as z:
        a = {k: z[k] for k in z.files}
    if "x_test" in a and a["x_test"].shape == a["x_du"].shape and np.array_equal(a["y_test"], a["y_du"]) and np.abs(a["x_test"] - a["x_du"]).max() < 1e-3:
        np.savez_compressed(d / "slim.tmp.npz", **{k: v for k, v in a.items() if k not in ("x_test", "y_test", "logits_test")})
        os.replace(d / "slim.tmp.npz", f)
        print("[SLIM] Test = D_U", flush=True)


def run_env(dataset, cmd=()):
    t, var = SETS[dataset]
    assert "dino_vitb16" not in cmd or have("dino"), "DINO ViT-B/16 is not on this volume: run prep with dino in --sets"
    root, h = have(t), f"{HUB}/hub"
    assert root, f"{t} is not on this volume: run check, then prep"
    env = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", TORCH_HOME=HUB,
               SIMGCD_DINO_REPO=f"{h}/facebookresearch_dinov2_main", SIMGCD_DINO_WEIGHTS=f"{h}/checkpoints/dinov2_vitb14_pretrain.pth")
    env[var] = unpack_herb(root) if t == "herb" else root
    assert os.path.isfile(env["SIMGCD_DINO_WEIGHTS"]) and os.path.isfile(env["SIMGCD_DINO_REPO"] + "/hubconf.py"), "DINOv2 is not on this volume"
    return env


def train(j, d, env, cwd, commit):
    """One attempt at one run. d/attempts.json keeps the minutes of all attempts together, so the cost cap holds over restarts."""
    name, bf = j["run_name"], d / "attempts.json"
    if (d / "summary.json").is_file():
        return f"SKIP {name}: already done"
    d.mkdir(parents=True, exist_ok=True)
    try:
        book = json.loads(bf.read_text(encoding="utf-8")) if bf.is_file() else []
    except ValueError:
        book = []
    spent, n = sum(a["minutes"] for a in book), len(book) + 1
    last = max([a["epoch"] for a in book] or [0])
    if spent >= j["cap"]:
        return f"STOPPED {name}: {spent:.0f} minutes used, cap {j['cap']:.0f}. Raise --cap_factor to go on"
    if len(book) >= 4 and all(a["end"].startswith("error") and a["epoch"] == last for a in book[-4:]) and not j.get("force"):
        return f"GAVE UP {name}: 4 errors in a row at epoch {last}, see run.log. After a repair: launch with --force"
    t0, me = time.time(), {"start": time.strftime("%Y-%m-%d %H:%M:%S"), "epoch": last, "minutes": 0.0, "end": "running, or the machine was taken away"}
    book.append(me)

    def note(end=None):
        me["minutes"] = round((time.time() - t0) / 60, 2)
        if end:
            me["end"] = end
        tmp = d / "attempts.json.tmp"
        tmp.write_text(json.dumps(book, indent=1), encoding="utf-8")
        os.replace(tmp, bf)
        commit()

    say = f"[ATTEMPT {n}] {name}: " + (f"goes on after epoch {last}" if last else "from the start") + f", {spent:.0f} minutes used before"
    p = None
    with open(d / "run.log", "a", encoding="utf-8") as lf:
        def out(x):
            print(f"[{name}] {x}", flush=True)
            lf.write(x + "\n")
        try:
            out(say)
            note()
            p = subprocess.Popen(j["cmd"], cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in p.stdout:
                out(line.rstrip("\n"))
                if line.startswith("[CKPT] epoch "):
                    me["epoch"] = int(line.split()[2])
                if line.startswith("[CKPT] epoch ") or "[MILESTONE" in line:
                    lf.flush()
                    note()  # the checkpoint is safe on the volume from here on
                if j.get("drill") and n == 1 and line.startswith("[CKPT] epoch "):
                    raise RuntimeError("DRILL: this attempt is killed on purpose, Modal must start it again")
                if spent + (time.time() - t0) / 60 > j["cap"]:
                    p.kill()
                    p.wait()
                    out(f"[STOPPED] cap of {j['cap']:.0f} minutes reached")
                    note("cap")
                    return f"STOPPED {name}: cap of {j['cap']:.0f} minutes"
            rc = p.wait()
            if rc or not (d / "summary.json").is_file():
                raise RuntimeError(f"{name} failed with code {rc}")
        except BaseException as e:  # KeyboardInterrupt = Modal takes the machine away; the checkpoint was committed before
            if p is not None and p.poll() is None:
                p.kill()
                p.wait()
            taken = isinstance(e, (KeyboardInterrupt, SystemExit))
            out(f"[ATTEMPT {n} ENDED] {type(e).__name__}: {str(e)[:200]}, last checkpoint: epoch {me['epoch']}")
            lf.flush()
            note("the machine was taken away" if taken else "killed on purpose" if "DRILL" in str(e) else f"error: {str(e)[:200]}")
            raise
        out(f"[DONE] attempts {n}, minutes in all {spent + (time.time() - t0) / 60:.0f}")
        lf.flush()
    for f in ("last.pt", "prev.pt", "last.pt.tmp"):  # the run is complete, summary.json and final_features.npz are there
        (d / f).unlink(missing_ok=True)
    if "_herb_" in name:
        slim(d)
    note("done")
    return f"DONE {name}: {n} attempts, {sum(a['minutes'] for a in book):.0f} minutes"


# retries: for errors. After a preemption Modal starts the same input again by itself, whatever this number is.
@app.function(image=image, gpu="L4", volumes={STORE: volume}, cpu=4.0, memory=16384, timeout=20 * 60 * 60,
              retries=modal.Retries(max_retries=4, backoff_coefficient=1.0, initial_delay=20.0), max_containers=4)
def run_one(j):
    try:
        volume.reload()
    except RuntimeError as e:  # a new machine has the newest state anyway
        print("volume.reload:", e, flush=True)
    return train(j, Path(OUT) / j["run_name"], run_env(j["dataset"], j["cmd"]), REPO, volume.commit)


@app.function(image=image, volumes={STORE: volume}, cpu=2.0, memory=4096, timeout=20 * 60)
def look():
    h = f"{HUB}/hub"
    runs = {}
    for d in sorted(Path(OUT).iterdir()) if os.path.isdir(OUT) else []:
        if d.is_dir():
            b = json.loads((d / "attempts.json").read_text(encoding="utf-8")) if (d / "attempts.json").is_file() else []
            runs[d.name] = {"done": (d / "summary.json").is_file(), "checkpoint_epoch": max([a["epoch"] for a in b] or [0]), "minutes": round(sum(a["minutes"] for a in b), 1),
                            "attempts": len(b), "last_end": b[-1]["end"] if b else "", "files": [f for f in KEEP if (d / f).is_file()]}
    return {"data": {t: have(t) for t in ("in100", "c100", "air", "cub", "cars", "herb", "dino")}, "dinov2_repo": os.path.isfile(f"{h}/facebookresearch_dinov2_main/hubconf.py"),
            "dinov2_weights": os.path.isfile(f"{h}/checkpoints/dinov2_vitb14_pretrain.pth"), "runs": runs}


@app.function(image=image, volumes={STORE: volume}, cpu=8.0, memory=16384, timeout=120 * 60)
def prep_volume(sets):
    done = []
    if not os.path.isfile(f"{HUB}/hub/checkpoints/dinov2_vitb14_pretrain.pth"):
        import torch
        os.environ["TORCH_HOME"] = HUB
        torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", trust_repo=True)
        done.append("dinov2")
    for t in sets:
        if have(t):
            continue
        if t == "dino":
            import torch
            os.environ["TORCH_HOME"] = HUB
            torch.hub.load("facebookresearch/dino:main", "dino_vitb16", trust_repo=True)
        elif t in KAGGLE:  # the same way as v13m
            z, src, store = f"/tmp/{t}.zip", f"/tmp/input_{t}", f"/tmp/store_{t}"
            if os.path.isfile(f"{STORE}/{t}.zip"):  # put there by hand if the direct download is refused
                shutil.copyfile(f"{STORE}/{t}.zip", z)
            else:
                subprocess.run(["curl", "-sSL", "--fail", "--retry", "3", "-o", z, f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE[t]}"], check=True)
            subprocess.run(["unzip", "-q", z, "-d", src], check=True)
            os.remove(z)
            subprocess.run([sys.executable, "-u", "/root/cache_images.py", "--set", t, "--input", src, "--store", store, "--work", REPO, "--procs", "8"], check=True)
            if t == "in100":
                shutil.copytree(f"{store}/data/imagenet", f"{DATA}/imagenet100_256", dirs_exist_ok=True)
            else:  # -h: an image that needed no resizing is a link to the original
                subprocess.run(["tar", "-chf", "/tmp/herb.tar", "-C", f"{store}/data", "herbarium"], check=True)
                os.makedirs(DATA, exist_ok=True)
                shutil.copyfile("/tmp/herb.tar", f"{DATA}/herbarium_256.tar.part")
                os.replace(f"{DATA}/herbarium_256.tar.part", f"{DATA}/herbarium_256.tar")
        elif t in ("c100", "air"):
            import torchvision
            os.makedirs(f"{DATA}/{'cifar100' if t == 'c100' else 'aircraft'}", exist_ok=True)
            if t == "c100":
                torchvision.datasets.CIFAR100(root=f"{DATA}/cifar100", train=True, download=True)
            else:
                torchvision.datasets.FGVCAircraft(root=f"{DATA}/aircraft", split="trainval", download=True)
        else:
            raise SystemExit(f"{t} cannot be downloaded here: upload it with `modal volume put`, or leave its kernels on Kaggle")
        volume.commit()
        assert have(t), f"{t} is still not complete"
        done.append(t)
    volume.commit()
    return done or ["nothing to do"]


def jobs_of(kernels="", runs="", cap_factor=1.25, force=False):
    """The runs of these kernels of kaggle_v14.py, with exactly the same training command plus --ckpt_every."""
    sys.path.insert(0, str(HERE))
    import kaggle_v14
    import modal_v8
    modal_v8.OUT_ROOT = OUT
    want = [r for k in kernels.split(",") if k.strip() for r in kaggle_v14.PLAN[int(k)][1]] + [r for r in runs.split(",") if r.strip()]
    pool = {j["run_name"]: j for p in ("kaggle_v14", "kaggle_v14_base", "kaggle_v12_sim", "v14_smoke", "v14_long", "kaggle_v14_last", "v14_orig") for j in modal_v8.PACKS[p]}
    out = []
    for r in want:
        assert r in pool, f"{r} is not a run of step 14"
        j = pool[r]
        assert j["dataset"] in SETS and j.get("host") != "selex", f"{r}: SelEx stays on Kaggle"
        every = 1 if j.get("epochs", 100) < 10 else EVERY
        out.append({"run_name": r, "dataset": j["dataset"], "cmd": modal_v8.command(j) + ["--ckpt_every", str(every)], "cap": j["minutes"] * cap_factor,
                    "est": 0.82 * j["minutes"], "force": force})
    return out


@app.local_entrypoint()
def check():
    print(json.dumps(look.remote(), indent=1))


@app.local_entrypoint()
def prep(sets: str = "in100,c100"):
    print("prepared:", prep_volume.remote([x.strip() for x in sets.split(",") if x.strip()]))


@app.local_entrypoint()
def drill(run: str = "v14_smoke_in100_s0_2ep_m0sr"):
    """The whole chain for real: checkpoint, commit, death, new start by Modal, go on."""
    j = dict(jobs_of(runs=run)[0], drill=True)
    j["run_name"], old = j["run_name"] + "_drill" + time.strftime("%H%M"), j["run_name"]
    j["cmd"] = [j["run_name"] if x == old else x for x in j["cmd"]]
    print(run_one.remote(j))
    r = look.remote()["runs"][j["run_name"]]
    print(json.dumps(r, indent=1))
    print("DRILL PASS" if r["done"] and r["attempts"] == 2 and r["checkpoint_epoch"] == 1 else "DRILL FAIL: do not launch, send run.log")


@app.local_entrypoint()
def launch(budget: float, kernels: str = "", runs: str = "", cap_factor: float = 1.25, dry: bool = False, force: bool = False):
    jobs = jobs_of(kernels, runs, cap_factor, force)
    usd = sum(j["est"] for j in jobs) / 60 * USD_HOUR
    worst = sum(j["cap"] for j in jobs) / 60 * USD_HOUR
    for j in jobs:
        print(f"{j['run_name']}: about {j['est']:.0f} minutes, cap {j['cap']:.0f}" + ("\n   " + " ".join(j["cmd"]) if dry else ""), flush=True)
    print(f"[COST] {len(jobs)} runs, about {usd:.1f} USD, stopped by the caps at about {worst:.1f} USD. Budget given: {budget:.1f} USD", flush=True)
    assert usd <= budget, "the estimate is above --budget (what is left of the free credit of this account in this month)"
    if dry:
        return
    for j in jobs:
        print("[SPAWNED]", j["run_name"], run_one.spawn(j).object_id, flush=True)


@app.local_entrypoint()
def status():
    for n, r in look.remote()["runs"].items():
        print(f"{n}: {'DONE' if r['done'] else 'epoch ' + str(r['checkpoint_epoch'])}, {r['minutes']:.0f} min, {r['attempts']} attempts, last: {r['last_end']}")


def download(vol, runs, dst):
    """File by file: `modal volume get` of a folder ended with Errno 13 on Windows (report of v13m)."""
    for n, r in runs.items():
        if not r["done"]:
            continue
        d = Path(dst) / n
        if (d / "final_features.npz").is_file() and (d / "summary.json").is_file():
            continue
        d.mkdir(parents=True, exist_ok=True)
        for f in r["files"]:
            with open(d / (f + ".part"), "wb") as fh:
                for b in vol.read_file(f"outputs/v14_modal/{n}/{f}"):
                    fh.write(b)
            os.replace(d / (f + ".part"), d / f)
        print("[FETCHED]", n, flush=True)


@app.local_entrypoint()
def fetch(dst: str = "runs_r14/modal"):
    download(volume, look.remote()["runs"], dst)
