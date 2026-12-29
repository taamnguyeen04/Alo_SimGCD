"""Kaggle side of step 13: ImageNet-100-LT and Herbarium 19, the two sets that published LT-GCD papers use. The model is locked (pt9_w30l); nothing here
tunes it. Same T4 x2 and same way of running as kaggle_v12.py. Our runs stop at 60% of the epochs, are checked, and go on from their checkpoint only after GO.
It replaces step 12b.

  python kaggle_v13.py plan
  python kaggle_v13.py dry --kernel 1                        (no GPU: prints the commands)
  python kaggle_v13.py build --kernel 0 --part a --push [--user U]    (0 = smoke first; then --part b on the SAME account)
  python kaggle_v13.py build --kernel 2 --push                        (1-12 run in one piece, 13-20 in parts a and b)
  python kaggle_v13.py fetch --ref <user>/<slug> --dst runs_r13\\kaggle
"""
import argparse
import base64
import io
import json
import os
import shutil
import subprocess
import sys
import types
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
IN100_DATASET, HERB_DATASET = "minhtmnguyntrn/imagenet100-cmc", "parkjohnychae/herbarium-2019"  # the sources of the runs of 18 and 23 December
SKIP_DIRS = {"__pycache__", ".git", "build_kaggle_sowf", "build_kaggle_v8", "build_kaggle_v8f", "build_kaggle_v9", "build_kaggle_v10", "build_kaggle_v11", "build_kaggle_v12", "build_kaggle_v12b", "build_kaggle_v13", "outputs", "dev_outputs", "log", "tests", "docs",
             "assets", "scripts", "tools", "splits", "venv", ".venv", "kaggle_out", "claude"}
SPLIT_FILES = ("imageNet_100_LT_train_cmc.txt", "ImageNet_100_test_cmc.txt", "imageNet_100_LT_train.txt", "ImageNet_100_test.txt")

EP = {"in100": 100, "herb": 50}
MODELS = {"w30l": ("pt9_w30l", "simgcd_pt"), "free": ("pt11_free", "simgcd_free")}  # (on BaCon, on SimGCD)


def make_plan(model="w30l"):
    r = lambda t, arm, *seeds: [f"v13_{t}_s{s}_{EP[t]}ep_{arm}" for s in seeds]
    p = {0: ("v13_smoke", ["v13_smoke_herb_s0_2ep_w1l", "v13_smoke_in100_s0_2ep_simgcd_w1l"]),
         1: ("v13_smoke_selex", ["v13_smoke_in100_s0_2ep_selex", "v13_smoke_herb_s0_2ep_selex"])}
    # baselines: the same whatever the model is, in one piece
    p.update({2 + s: ("kaggle_v13_base", r("in100", "bacon", s) + r("in100", "simgcd", s)) for s in (0, 1, 2)})
    p.update({5 + s: ("kaggle_v13_base", r("herb", "bacon", s) + r("herb", "simgcd", s)) for s in (0, 1, 2)})
    p[8] = ("kaggle_v13_selex", [f"v13_in100_s{s}_20ep_selex" for s in (0, 1, 2)])
    p[9], p[10] = ("kaggle_v13_selex", r("herb", "selex", 0, 1)), ("kaggle_v13_selex", r("herb", "selex", 2))
    p[11] = ("kaggle_v13_orig", [f"v13_in100_s{s}_200ep_bacon_orig" for s in (1, 2)])
    p[12] = ("kaggle_v13_orig", ["v13_in100_s0_200ep_bacon_orig"])  # only if the old run bacon_orig_v2_in100_s0_200ep_plain cannot be downloaded
    # ours, in two parts: 13-16 on BaCon (first), 17-20 on SimGCD (only after GO)
    k = 13
    for arm in MODELS[model]:
        for t in ("in100", "herb"):
            for seeds in ((0, 1), (2,)):
                p[k] = ("kaggle_v13_ours", r(t, arm, *seeds))
                k += 1
    return p


PLAN = make_plan()

KERNEL = r'''# ProtoTail v13 (step 13, no SW-GCD, no PLDA) Kaggle runner: __RUNS__
import base64, io, json, os, shutil, subprocess, sys, time, zipfile
RUNS = __RUNS_LIST__
PACK = "__PACK__"
PART = "__PART__"  # "a": stop every run at its check epoch, "b": go on from the checkpoints of part a, "": whole runs
DRY = os.environ.get("V8E_DRY") == "1"
BUNDLE_B64 = """__B64__"""
WORK = os.environ.get("V8E_WORK", "/kaggle/working")
INPUT = os.environ.get("V8F_INPUT", "/kaggle/input")
ROOT, OUT, STORE = WORK + "/v8f_code", WORK + "/v8_out", os.environ.get("V8E_STORE", "/tmp/v8f_store")
DEADLINE_MIN = 680  # everything, data included, ends after 11 h 20 min; Kaggle's limit is 12 h
T0 = time.time()
os.makedirs(ROOT, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE_B64.encode("ascii")))) as z:
    z.extractall(ROOT)
os.chdir(ROOT)
os.makedirs(OUT, exist_ok=True)
NEED = [t for t in ("in100", "herb") if any(f"_{t}_" in r for r in RUNS)]
meta = {"runs": RUNS, "pack": PACK, "need": NEED}


def sh(c):
    print("+", " ".join(c), flush=True)
    return subprocess.run(c).returncode


def prep(t):
    r = subprocess.run([sys.executable, "-u", "cache_images.py", "--set", t, "--input", INPUT, "--store", STORE, "--work", "worktree_v8"], capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-3000:], flush=True)
    line = [x for x in r.stdout.splitlines() if x.startswith("[CACHE]")]
    assert r.returncode == 0 and line, f"data of {t} could not be prepared"
    return json.loads(line[-1][8:])


def part_args():
    return ["--part", PART] + (["--resume_from", INPUT] if PART == "b" else []) if PART else []


def slim():
    """Part a: stop_features.npz already holds the features of the check epoch, so the copies saved at the milestones are dropped. Herbarium: Test is D_U, so the second copy is dropped (score_r13.py knows), and so are the features saved in the middle of training."""
    import numpy as np
    for r in RUNS if PART == "a" else []:
        for m in os.listdir(f"{OUT}/{r}") if os.path.isfile(f"{OUT}/{r}/stop_features.npz") else []:
            if m.startswith("ep") and m.endswith("_features.npz"):
                os.remove(f"{OUT}/{r}/{m}")
    for r in RUNS:
        f = f"{OUT}/{r}/final_features.npz"
        if "_herb_" not in r or not os.path.isfile(f):
            continue
        for m in os.listdir(f"{OUT}/{r}"):
            if m.startswith("ep") and m.endswith("_features.npz"):
                os.remove(f"{OUT}/{r}/{m}")
        with np.load(f) as z:
            d = {k: z[k] for k in z.files}
        if "x_test" in d and d["x_test"].shape == d["x_du"].shape and np.array_equal(d["y_test"], d["y_du"]) and np.abs(d["x_test"] - d["x_du"]).max() < 1e-3:
            np.savez_compressed(f + ".tmp.npz", **{k: v for k, v in d.items() if k not in ("x_test", "y_test", "logits_test")})
            os.replace(f + ".tmp.npz", f)
            print("[SLIM]", r, "Test = D_U", flush=True)


rc, err = 1, ""
try:
    if DRY:
        for t in NEED if os.environ.get("V8F_DRY_DATA") == "1" else []:
            print("[DATA]", t, prep(t), flush=True)
        rc = sh([sys.executable, "-u", "run_jobs.py", "--pack", PACK, "--runs", ",".join(RUNS), "--store", STORE, "--out", OUT, "--dry_run"] + part_args())
        sys.exit(rc)
    sh([sys.executable, "-m", "pip", "install", "-q", "loguru"])
    import torch, torchvision
    names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    meta.update(gpus=names, torch=torch.__version__, torchvision=torchvision.__version__, cpus=os.cpu_count())
    print("[KAGGLE]", meta, flush=True)
    assert names, "no GPU in this session: turn the accelerator on"
    for t in NEED:
        meta["data_" + t] = prep(t)
    os.environ["TORCH_HOME"] = STORE + "/torch-cache"
    torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", trust_repo=True)
    hub = STORE + "/torch-cache/hub"
    assert os.path.isfile(hub + "/facebookresearch_dinov2_main/hubconf.py") and os.path.isfile(hub + "/checkpoints/dinov2_vitb14_pretrain.pth"), os.listdir(hub)
    meta["setup_min"] = round((time.time() - T0) / 60, 1)
    json.dump(meta, open(OUT + "/kaggle_meta.json", "w"), indent=1)
    g = len(names)
    rc = sh([sys.executable, "-u", "run_jobs.py", "--pack", PACK, "--runs", ",".join(RUNS), "--store", STORE, "--out", OUT, "--jobs", str(min(2, g)),
             "--gpus", ",".join(str(i) for i in range(min(2, g))), "--slow", "3.0", "--num_workers", "2",
             "--deadline_min", str(DEADLINE_MIN - meta["setup_min"]), "--est_factor", "1.7", "--done_file", OUT + "/done.txt", "--live"] + part_args())
    slim()
except SystemExit:
    raise
except BaseException as e:
    err = f"{type(e).__name__}: {e}"
    print("[KAGGLE ERROR]", err, flush=True)
if not DRY:
    meta.update(rc=rc, error=err, total_min=round((time.time() - T0) / 60, 1))
    json.dump(meta, open(OUT + "/kaggle_meta.json", "w"), indent=1)
    shutil.rmtree(ROOT, ignore_errors=True)
    print(open(OUT + "/done.txt").read() if os.path.isfile(OUT + "/done.txt") else "no done.txt", flush=True)
    print("[KAGGLE END]", json.dumps(meta), flush=True)
sys.exit(0)  # always 0: Kaggle keeps the outputs; failures are in done.txt and kaggle_meta.json
'''


def _load_modal_v8():
    class _NoModal(types.ModuleType):
        def __getattr__(self, name):
            return self

        def __call__(self, *a, **k):
            return a[0] if len(a) == 1 and callable(a[0]) and not k else self

    sys.modules["modal"] = _NoModal("modal")
    sys.path.insert(0, str(HERE))
    import modal_v8
    return modal_v8


def bundle(work: Path) -> str:
    assert (work / "sowf_a6000" / "train_bacon_v8.py").is_file() and (work / "sowf_a6000" / "train_simgcd_v8.py").is_file() and (work / "sowf_a6000" / "train_selex_killtest.py").is_file() and (work / "sowf_a6000" / "proto_evidence.py").is_file(), \
        f"no v8 worktree at {work}: run 01_make_worktree.py first"
    splits = [work / "splits" / "imagenet100" / f for f in SPLIT_FILES]
    assert all(p.is_file() for p in splits) and (work / "data" / "ssb_splits" / "herbarium_19_class_splits.pkl").is_file(), f"split files are missing in {work}"
    buf, n = io.BytesIO(), 0
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in ("run_jobs.py", "modal_v8.py", "cache_images.py"):
            z.write(HERE / f, f)
            n += 1
        for root, dirs, files in os.walk(work):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not (Path(root) == work and d == "data_uq_idxs_bacon"))
            for f in sorted(files):
                if f.endswith(".py") or (f.endswith(".pkl") and "ssb_splits" in root):
                    p = Path(root) / f
                    z.write(p, "worktree_v8/" + p.relative_to(work).as_posix())
                    n += 1
        for p in splits:
            z.write(p, "worktree_v8/" + p.relative_to(work).as_posix())
            n += 1
    raw = buf.getvalue()
    b64 = base64.b64encode(raw).decode("ascii")
    print(f"[bundle] {n} files, {len(raw) / 1024:.0f} KB zipped, {len(b64) / 1024:.0f} KB as text")
    assert len(b64) < 950_000, "bundle too large for one Kaggle script: remove big .py files from the worktree copy"
    return b64


def kaggle_user() -> str:
    try:
        import kaggle  # noqa: F401
        u = kaggle.api.get_config_value("username")
        if u:
            return str(u)
    except Exception:
        pass
    kj = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle")) / "kaggle.json"
    if kj.is_file():
        return json.loads(kj.read_text(encoding="utf-8"))["username"]
    sys.exit("cannot tell the active Kaggle account: pass --user")


def build(kernel, user, work, machine, push, part="", model="w30l"):
    pack, runs = make_plan(model)[kernel]
    m = _load_modal_v8()
    stops = [bool(j.get("stop")) for j in m.PACKS[pack] if j["run_name"] in runs]
    assert all(stops) == bool(part) and any(stops) == bool(part), f"kernel {kernel} " + ("runs in two parts: give --part a, then --part b" if any(stops) else "runs in one piece: leave --part out")
    allowed = {j["run_name"] for j in m.PACKS[pack]}
    bad = [r for r in runs if r not in allowed]
    assert not bad, f"not in pack {pack}: {bad}"
    text = KERNEL.replace("__RUNS_LIST__", json.dumps(runs)).replace("__RUNS__", ", ".join(runs)).replace("__PACK__", pack).replace("__PART__", part).replace("__B64__", bundle(work))
    compile(text, "run_script.py", "exec")
    key = f"k{kernel}" + ("f" if model == "free" and kernel >= 13 else "")
    slug = f"v13-pt-{key}{part}"
    d = HERE / "build_kaggle_v13" / slug
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "run_script.py").write_text(text, encoding="utf-8")
    ds_list = [d for t, d in (("in100", IN100_DATASET), ("herb", HERB_DATASET)) if any(f"_{t}_" in r for r in runs)]
    meta = {"id": f"{user}/{slug}", "title": f"v13 pt {key}{part}", "code_file": "run_script.py", "language": "python", "kernel_type": "script",
            "is_private": "true", "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true",
            "dataset_sources": ds_list, "competition_sources": [], "kernel_sources": [f"{user}/v13-pt-{key}a"] if part == "b" else []}
    if machine:
        meta["machine_shape"] = machine
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if part == "b":
        print(f"  part b reads the checkpoints of {meta['kernel_sources'][0]}, so it must run on the same account ({user})")
    print(f"[built] {d}\n  kernel {meta['id']}  pack {pack}\n  runs {runs}\n  datasets {meta['dataset_sources']}")
    if push:
        r = subprocess.run(["kaggle", "kernels", "push", "-p", str(d)], capture_output=True, text=True)
        print((r.stdout or "") + (r.stderr or ""))
        if r.returncode != 0 or "error" in (r.stdout + r.stderr).lower():
            sys.exit("push failed")
        print(f"PUSHED: kaggle kernels status {meta['id']}")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "build", "dry", "fetch"])
    ap.add_argument("--kernel", type=int, default=-1, help="0, 1 = smoke, 2-12 = baselines, 13-20 = ours (two parts), see `plan`")
    ap.add_argument("--part", default="", choices=["", "a", "b"], help="a = up to the check epoch, b = the rest, same account as part a")
    ap.add_argument("--model", default="w30l", choices=list(MODELS), help="our model in kernels 13-20: w30l = pt9_w30l (locked), free = pt11_free (only if Tam asks)")
    ap.add_argument("--user", default="")
    ap.add_argument("--work", default=str(HERE / "worktree_v8"))
    ap.add_argument("--machine", default="NvidiaTeslaT4", help='Kaggle machine shape; "" leaves it to Kaggle')
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--ref", default="", help="<user>/<slug> for fetch")
    ap.add_argument("--dst", default=str(HERE / "runs_r13" / "kaggle"))
    ap.add_argument("--fake_input", default="", help="dry only: a folder that stands for /kaggle/input, to test how the data are found")
    a = ap.parse_args()
    if a.cmd == "plan":
        m = _load_modal_v8()
        for md in MODELS:
            pl, tot = make_plan(md), 0.0
            for k, (pack, rs) in pl.items():
                js = [next(j for j in m.PACKS[pack] if j["run_name"] == r) for r in rs]
                w = [0.0, 0.0]
                for j in js:  # two GPUs, one run on each, 1.7 = T4 against the Modal estimate
                    w[w.index(min(w))] += j["minutes"] * 1.7 / 60
                tot += max(w)
                if md == a.model:
                    print(f"kernel {k} ({pack}){' parts a, b' if js[0].get('stop') else ''}: {', '.join(rs)}   ~{max(w):.1f} h")
            allr = [r for _, rs in pl.values() for r in rs]
            assert len(set(allr)) == len(allr), "a run is planned twice"
            if md == a.model:
                print(f"{len(allr) - 4} runs, about {tot:.0f} h of Kaggle sessions if every kernel runs to its end; model {md}: {MODELS[md]}")
        return
    if a.cmd == "fetch":
        tmp = Path(a.dst) / ("_dl_" + a.ref.replace("/", "_"))
        tmp.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(["kaggle", "kernels", "output", a.ref, "-p", str(tmp)], capture_output=True, text=True)
        print((r.stdout or "") + (r.stderr or ""))
        got = []
        for sm in list(tmp.rglob("summary.json")) + list(tmp.rglob("partial.json")):
            run = sm.parent
            if not run.is_dir() or (sm.name == "partial.json" and (run / "summary.json").is_file()):
                continue  # moved already, or a finished run that still holds the note of part a
            dst = Path(a.dst) / ("part_a" if sm.name == "partial.json" else "") / run.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                shutil.rmtree(dst)
            shutil.move(str(run), str(dst))  # not copied: the Herbarium files are large
            got.append(run.name)
        for f in list(tmp.rglob("kaggle_meta.json")) + list(tmp.rglob("done.txt")):
            print(f.name, ":", f.read_text(encoding="utf-8").strip()[:600])
        print("runs fetched:", got or "none (look in", tmp, "for run.log and the kernel log)")
        return
    assert a.kernel in PLAN, f"--kernel must be one of {sorted(PLAN)}"
    d = build(a.kernel, a.user or ("dry" if a.cmd == "dry" else kaggle_user()), Path(a.work).resolve(), a.machine, a.push and a.cmd == "build", a.part, a.model)
    if a.cmd == "dry":
        tmp = d / "_dry"
        env = dict(os.environ, V8E_DRY="1", V8E_WORK=str(tmp), V8E_STORE=str(tmp / "store"))
        if a.fake_input:
            env.update(V8F_INPUT=str(Path(a.fake_input).resolve()), V8F_DRY_DATA="1")
        sys.exit(subprocess.run([sys.executable, str(d / "run_script.py")], env=env).returncode)


if __name__ == "__main__":
    main()
