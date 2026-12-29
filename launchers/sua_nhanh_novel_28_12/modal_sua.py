"""4 runs on Modal L4: ProtoTail with a slower backbone (arm S), and the same with the Novel branch repaired (arm R, model/sua.py), ImageNet-100-LT and CIFAR-100-LT IR 100, seed 0.
Put this file next to code_sua. The volume, the data on it and the survival of preemption are those of v14/modal_v14.py; data that is missing is prepared with modal_v14.py::prep.
Never above 30 USD spent in the month on one account.
  modal run          modal_sua.py::check                              data on the volume, state of the runs; CPU, cents
  modal run          modal_sua.py::trial --data in100                 2 epochs of arm R, one repair after epoch 1, killed on purpose there; about 0.25 USD
  modal run          modal_sua.py::launch --runs "in100_S,in100_R" --budget 8 --dry
  modal run --detach modal_sua.py::launch --runs "in100_S,in100_R" --budget 8
  modal run          modal_sua.py::status
  modal run          modal_sua.py::fetch --dst runs
The same launch command goes on from the last checkpoint of a run that stopped; finished runs are skipped.
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
CODE, STORE = "/root/sua", "/bacon-storage"
DATA, OUT, HUB = f"{STORE}/data", f"{STORE}/outputs/sua_novel", f"{STORE}/torch-cache"
USD_HOUR = 1.25                                  # L4 + 4 CPU + 16 GB, from an earlier bill
MINUTES = {"in100": 170, "c100": 130}            # 100 epochs, from the bills of the runs of 26/12; the trial measures it again
KEEP = ("run.log", "summary.json", "attempts.json", "final_features.npz")

app = modal.App("prototail-sua")
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("loguru", "numpy<2", "pandas", "scikit-learn", "scipy", "tqdm", "pillow", "matplotlib", "tensorboard", "opencv-python-headless", "torch", "torchvision")
    .add_local_dir(str(HERE / "code_sua"), remote_path=CODE, ignore=["**/__pycache__", "outputs", "*.pt.tmp"])
)
volume = modal.Volume.from_name("bacon-storage", create_if_missing=False)

FIND = """
import sys, os
sys.path.insert(0, '.')
from argparse import Namespace
from data.imagenet import get_imagenet_100_datasets
d = get_imagenet_100_datasets(None, None, args=Namespace(data_root=sys.argv[1]))
p = d['train_labelled'].img_path + [x for q in d['train_unlabelled'].datasets for x in q.img_path] + d['test'].img_path
print('FOUND', sum(os.path.isfile(x) for x in p), len(d['train_labelled']), len(d['train_unlabelled']), len(d['test']))
"""


def have(data):
    if data == "c100":
        return f"{DATA}/cifar100" if os.path.isfile(f"{DATA}/cifar100/cifar-100-python/train") else None
    for d in (f"{DATA}/imagenet100_256", f"{DATA}/imagenet", f"{DATA}/imagenet100"):
        if os.path.isdir(d):
            r = subprocess.run([sys.executable, "-c", FIND, d], cwd=CODE, capture_output=True, text=True)
            if "FOUND 17205 3166 9039 5000" in r.stdout:
                return d
            print(d, r.stdout[-200:], r.stderr[-600:], flush=True)
    return None


def dino():
    h = f"{HUB}/hub"
    r, w = f"{h}/facebookresearch_dinov2_main", f"{h}/checkpoints/dinov2_vitb14_pretrain.pth"
    return (r, w) if os.path.isfile(f"{r}/hubconf.py") and os.path.isfile(w) else None


def command(name, out, epochs=100, early=False):
    """Arm S = arm A of 26/12 (the original launcher, configuration Full, 100 epochs, seed 0, fp16, no Test in training) + --bb-lr-scale 0.1.
    Arm R = arm S with the old pseudo-labels replaced by --repair."""
    data, arm = name.split("_")[-2:]
    old = ["--enable-pseudo-labeling", "--pseudo-mode", "1", "--confidence-threshold", "0.9", "--pseudo-top-ratio", "0.8", "--max-samples-per-class", "500",
           "--pseudo-update-freq", "1" if early else "10", "--max-pseudo-iterations", "20", "--pseudo-warmup-epoch", "0" if early else "30",
           "--pseudo-conf-bar", "0.5", "--pseudo-bar-k", "2", "--pseudo-min-hi", "10",
           "--enable-novel-pseudo", "--novel-warmup-epoch", "0" if early else "50", "--novel-update-freq", "1" if early else "10", "--max-novel-iterations", "2",
           "--novel-max-samples", "100", "--novel-jaccard-th", "0.6", "--novel-agree-th", "0.7", "--novel-min-size", "10"]
    ds, imb = {"in100": ("imagenet100", "20"), "c100": ("cifar100", "100")}[data]
    return ["python", "-u", "-m", "model.bacon", "--dataset-name", ds, "--imb-ratio", imb, "--exp-root", out, "--use-exact-exp-root",
            "--epochs", str(epochs), "--stop-epoch", str(epochs), "--seed", "0", "--batch-size", "128", "--num-workers", "4", "--fp16", "--lr", "0.1", "--backbone", "dinov2_vitb14",
            "--warmup-teacher-temp-epochs", str(min(50, epochs)), "--est-freq", "10", "--ce-warmup", "1", "--alpha", "0", "--beta", "0.5",
            "--use-parts", "--num-slots", "3", "--part-lambda", "0.5", "--early-stop-patience", "0", "--time-budget-hours", "0", "--vis-freq", "0", "--no-test",
            "--save-freq", "1" if early else "5", "--print-freq", "20"] + ["--bb-lr-scale", "0.1"] + (
            ["--repair", "--repair-start", "1" if early else "30", "--repair-freq", "1" if early else "10"] if arm == "R" else old)


def train(j, d, env, cwd, commit):
    """One attempt at one run. d/attempts.json keeps the minutes of all attempts, so the cap holds over restarts."""
    name, bf, ck = j["run_name"], d / "attempts.json", d / "checkpoints" / "model_last.pt"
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
        return f"STOPPED {name}: {spent:.0f} minutes used, cap {j['cap']:.0f}"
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

    cmd, p = j["cmd"] + (["--resume", str(ck)] if ck.is_file() else []), None
    with open(d / "run.log", "a", encoding="utf-8") as lf:
        def out(x):
            print(f"[{name}] {x}", flush=True)
            lf.write(x + "\n")
        try:
            out(f"[ATTEMPT {n}] {name}: " + (f"goes on after epoch {last}" if ck.is_file() else "from the start") + f", {spent:.0f} minutes used before")
            note()
            p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, encoding="utf-8", errors="replace")
            for line in p.stdout:
                out(line.rstrip("\n"))
                saved = line.startswith("[CKPT] epoch ")
                if saved:
                    me["epoch"] = int(line.split()[2])
                    lf.flush()
                    note()                       # the checkpoint is safe on the volume from here on
                if saved and j.get("drill") and n == 1:
                    raise RuntimeError("DRILL: this attempt is killed on purpose, Modal must start it again")
                if spent + (time.time() - t0) / 60 > j["cap"]:
                    p.kill()
                    p.wait()
                    out(f"[STOPPED] cap of {j['cap']:.0f} minutes reached")
                    lf.flush()
                    note("cap")
                    return f"STOPPED {name}: cap of {j['cap']:.0f} minutes"
            rc = p.wait()
            if rc or not (d / "summary.json").is_file():
                raise RuntimeError(f"{name} failed with code {rc}")
        except BaseException as e:               # KeyboardInterrupt = Modal takes the machine away
            if p is not None and p.poll() is None:
                p.kill()
                p.wait()
            out(f"[ATTEMPT {n} ENDED] {type(e).__name__}: {str(e)[:200]}, last checkpoint: epoch {me['epoch']}")
            lf.flush()
            note("the machine was taken away" if isinstance(e, (KeyboardInterrupt, SystemExit)) else "killed on purpose" if "DRILL" in str(e) else f"error: {str(e)[:200]}")
            raise
        out(f"[DONE] attempts {n}, minutes in all {spent + (time.time() - t0) / 60:.0f}")
        lf.flush()
    note("done")
    return f"DONE {name}: {n} attempts, {sum(a['minutes'] for a in book):.0f} minutes"


def stage_in100(src, dst="/tmp/in100"):
    """Copy ImageNet-100 small files from FUSE volume to local container disk once."""
    ok = Path(dst) / ".ok"
    if ok.is_file():
        return dst
    import shutil
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.time()
    files = []
    for root, dirs, names in os.walk(src):
        rel = os.path.relpath(root, src)
        out_dir = os.path.join(dst, rel) if rel != "." else dst
        os.makedirs(out_dir, exist_ok=True)
        for nm in names:
            files.append((os.path.join(root, nm), os.path.join(out_dir, nm)))
    def _cp(pair):
        if not os.path.isfile(pair[1]):
            shutil.copyfile(pair[0], pair[1])
    with ThreadPoolExecutor(max_workers=16) as ex:
        list(ex.map(_cp, files))
    ok.write_text("ok", encoding="utf-8")
    print(f"[STAGE] copied {len(files)} files from {src} to {dst} in {time.time() - t0:.1f}s", flush=True)
    return dst


@app.function(image=image, gpu="L4", volumes={STORE: volume}, cpu=4.0, memory=16384, timeout=8 * 60 * 60,
              retries=modal.Retries(max_retries=4, backoff_coefficient=1.0, initial_delay=20.0), max_containers=4)
def run_one(j):
    try:
        volume.reload()
    except RuntimeError as e:                    # a new machine has the newest state anyway
        print("volume.reload:", e, flush=True)
    root, dn = have(j["data"]), dino()
    assert root and dn, f"{j['data']} or DINOv2 is not on this volume: v14/modal_v14.py::prep first"
    env = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", TORCH_HOME=HUB, TQDM_DISABLE="1", MPLBACKEND="agg", BACON_DINO_REPO=dn[0], BACON_DINO_WEIGHTS=dn[1])
    if j["data"] == "in100":
        env["IMAGENET_ROOT"] = stage_in100(root)
    else:
        env["CIFAR100_ROOT"] = root
    return train(j, Path(OUT) / j["run_name"], env, CODE, volume.commit)


@app.function(image=image, volumes={STORE: volume}, cpu=2.0, memory=4096, timeout=20 * 60)
def look(data=True):
    runs = {}
    for d in sorted(Path(OUT).iterdir()) if os.path.isdir(OUT) else []:
        if d.is_dir():
            b = json.loads((d / "attempts.json").read_text(encoding="utf-8")) if (d / "attempts.json").is_file() else []
            log = (d / "run.log").read_text(encoding="utf-8", errors="replace") if (d / "run.log").is_file() else ""
            runs[d.name] = {"done": (d / "summary.json").is_file(), "checkpoint_epoch": max([a["epoch"] for a in b] or [0]), "minutes": round(sum(a["minutes"] for a in b), 1), "attempts": len(b),
                            "last_end": b[-1]["end"] if b else "", "epoch_seconds": [float(x) for x in re.findall(r"epoch_time ([\d.]+)s", log)][-5:], "resumed": log.count("[RESUME] start_epoch"),
                            "pseudo": re.findall(r"\[PSEUDO-COUNT\] (\{.*\})", log)[-9:], "repair": re.findall(r"\[REPAIR\] (\{.*\})", log), "files": [f for f in KEEP if (d / f).is_file()]}
    return {"data": {t: have(t) for t in ("in100", "c100")} if data else {}, "dinov2": bool(dino()), "runs": runs}


def job(name, minutes, cap, **kw):
    return dict(run_name=name, data=name.split("_")[-2], cmd=None, est=minutes, cap=cap, **kw)


@app.local_entrypoint()
def check():
    print(json.dumps(look.remote(), indent=1))


@app.local_entrypoint()
def trial(data: str = "in100"):
    """The whole chain for real: repair, checkpoint, death, new start by Modal, go on with the pseudo labels, export. Prints what 100 epochs would cost."""
    assert data in MINUTES
    name = f"trial{time.strftime('%d%H%M')}_{data}_R"
    j = job(name, 12, 30, drill=True)
    j["cmd"] = command(name, f"{OUT}/{name}", epochs=2, early=True)
    print(run_one.remote(j))
    r = look.remote(False)["runs"][name]
    print(json.dumps(r, indent=1))
    ok = r["done"] and r["attempts"] == 2 and r["resumed"] == 1 and "final_features.npz" in r["files"] and len(r["repair"]) == 1
    total = min(r["epoch_seconds"]) * 100 / 60 * 1.1 + 8
    print(f"[TIME] {min(r['epoch_seconds']):.0f} s per epoch: about {total:.0f} minutes and {total / 60 * USD_HOUR:.1f} USD per run (plan: {MINUTES[data]} minutes)")
    print("TRIAL PASS" if ok and total <= MINUTES[data] * 1.3 else "TRIAL FAIL: do not launch, send run.log")


@app.local_entrypoint()
def launch(runs: str, budget: float, cap_factor: float = 1.3, dry: bool = False, force: bool = False):
    """runs: in100_S, in100_R, c100_S, c100_R, with commas and in quotes."""
    jobs = []
    for r in [x.strip() for x in runs.split(",") if x.strip()]:
        assert r in ("in100_S", "in100_R", "c100_S", "c100_R"), r
        n = f"sua_s0_{r}"
        j = job(n, MINUTES[r.split("_")[0]], MINUTES[r.split("_")[0]] * cap_factor, force=force)
        j["cmd"] = command(n, f"{OUT}/{n}")
        jobs.append(j)
        print(f"{n}: about {j['est']} minutes, cap {j['cap']:.0f}" + ("\n   " + " ".join(j["cmd"][1:]) if dry else ""), flush=True)
    usd, worst = (sum(j[k] for j in jobs) / 60 * USD_HOUR for k in ("est", "cap"))
    print(f"[COST] {len(jobs)} runs, about {usd:.1f} USD, stopped by the caps at about {worst:.1f} USD. Budget given: {budget:.1f} USD", flush=True)
    assert usd <= budget, "the estimate is above --budget"
    if not dry:
        for j in jobs:
            print("[SPAWNED]", j["run_name"], run_one.spawn(j).object_id, flush=True)


@app.local_entrypoint()
def status():
    for n, r in look.remote(False)["runs"].items():
        print(f"{n}: {'DONE' if r['done'] else 'epoch ' + str(r['checkpoint_epoch'])}, {r['minutes']:.0f} min, {r['attempts']} attempts, last: {r['last_end']}, s/epoch {r['epoch_seconds']}")
        for x in r["repair"] or r["pseudo"][-3:]:
            print("   ", x)


@app.local_entrypoint()
def fetch(dst: str = "runs"):
    for n, r in look.remote(False)["runs"].items():
        d = HERE / dst / n
        if not r["done"] or n.startswith("trial") or (d / "summary.json").is_file():
            continue
        d.mkdir(parents=True, exist_ok=True)
        for f in sorted(r["files"], key=lambda x: x == "summary.json"):      # summary last: it marks a complete download
            with open(d / (f + ".part"), "wb") as fh:
                for b in volume.read_file(f"outputs/sua_novel/{n}/{f}"):
                    fh.write(b)
            os.replace(d / (f + ".part"), d / f)
        print("[FETCHED]", n, flush=True)
