"""Kaggle side of step 11 (v11). No SW-GCD, no PLDA. Same data, same T4 x2 and same way of running as kaggle_v10.py, so the runs pair with the
bacon and pt9_w30l runs of steps 8 to 10. New: arms pt11_*, and the SimGCD host.

  python kaggle_v11.py plan
  python kaggle_v11.py dry --kernel 1                        (no GPU: prints the commands)
  python kaggle_v11.py build --kernel 1 --push [--user U]    (ROUND now, the others as score_r11.py says)
  python kaggle_v11.py fetch --ref <user>/<slug> --dst runs_r11\\kaggle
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
CARS_DATASET = "jutrera/stanford-car-dataset-by-classes-folder"
CUB_DATASET = "veeralakrishna/200-bird-species-with-11788-images"
SKIP_DIRS = {"__pycache__", ".git", "build_kaggle_sowf", "build_kaggle_v8", "build_kaggle_v8f", "build_kaggle_v9", "build_kaggle_v10", "build_kaggle_v11", "outputs", "dev_outputs", "log", "tests", "docs",
             "assets", "scripts", "tools", "splits", "venv", ".venv", "kaggle_out", "claude"}
SPLIT_PREFIXES = ("aircraft_ssb_k50_imb10", "aircraft_k80_imb10", "cub200_ssb_k100_imb10", "cub200_k100_imb10", "cars196_ssb_k98_imb10", "cars196_k98_imb10", "cifar100_k80_imb50")


def _k(arm, s):
    """One kernel = one arm and one seed on the three sets. Cars runs on one GPU, Aircraft then CUB on the other: about 3.3 h."""
    return [f"v11_{t}_s{s}_100ep_{arm}" for t in ("cars", "air", "cub")]


def _c(s, a, b):
    """CIFAR-100-LT: two runs side by side, one per GPU, about 4.4 h."""
    return [f"v11_c100_s{s}_100ep_{a}", f"v11_c100_s{s}_100ep_{b}"]


def _s(s):
    """SimGCD without and with the prototype loss, one seed, three sets (6 runs, two at a time)."""
    return [f"v11_{t}_s{s}_100ep_{a}" for t in ("cars", "air", "cub") for a in ("simgcd", "simgcd_pt")]


# kernel number -> (pack, runs). ROUND = seeds 0 and 1 of every arm, now. All others (third seed, C100 of the other arms, seeds 3 and 4) only as
# score_r11.py says after round 1.
PLAN = {}
for _i, _a in enumerate(("pt11_free", "pt11_nogate", "pt11_ns1", "pt11_lab15")):
    PLAN.update({3 * _i + 1 + s: ("kaggle_v11", _k(_a, s)) for s in (0, 1, 2)})
PLAN.update({13 + s: ("kaggle_v11_c100", _c(s, "pt11_free", "pt11_ns1")) for s in (0, 1, 2)})
PLAN.update({16 + s: ("kaggle_v11_sim", _s(s)) for s in (0, 1, 2)})
PLAN.update({19 + s: ("kaggle_v11_c100", _c(s, "pt11_lab15", "pt11_nogate")) for s in (0, 1, 2)})
for _i, _a in enumerate(("pt11_free", "pt11_ns1", "pt11_lab15", "pt11_nogate")):
    PLAN.update({22 + 2 * _i + s - 3: ("kaggle_v11_confirm", _k(_a, s)) for s in (3, 4)})
PLAN.update({30 + s: ("kaggle_v11", _k("pt11_freelab", s)) for s in (0, 1, 2)})
PLAN.update({33 + s: ("kaggle_v11", _k("pt11_w03", s)) for s in (0, 1, 2)})
PLAN.update({36 + s: ("kaggle_v11_c100", _c(s, "pt11_freelab", "pt11_w03")) for s in (0, 1, 2)})
for _i, _a in enumerate(("pt11_freelab", "pt11_w03")):
    PLAN.update({39 + 2 * _i + s - 3: ("kaggle_v11_confirm", _k(_a, s)) for s in (3, 4)})
ROUND = (1, 2, 30, 31, 33, 34, 10, 11, 7, 8, 13, 14, 4, 5, 16, 17)  # round 1 = seeds 0 and 1, in push order

KERNEL = r'''# ProtoTail v11 (step 11, no SW-GCD, no PLDA) Kaggle runner: __RUNS__
import base64, hashlib, io, json, os, shutil, subprocess, sys, time, zipfile
RUNS = __RUNS_LIST__
PACK = "__PACK__"
DRY = os.environ.get("V8E_DRY") == "1"
BUNDLE_B64 = """__B64__"""
WORK = os.environ.get("V8E_WORK", "/kaggle/working")
INPUT = os.environ.get("V8F_INPUT", "/kaggle/input")
ROOT, OUT, STORE = WORK + "/v8f_code", WORK + "/v8_out", os.environ.get("V8E_STORE", "/tmp/v8f_store")
DEADLINE_MIN = 600  # run_jobs stops the batch after 10 h; data and setup take well under 1 h, Kaggle's limit is 12 h
CUB_URL, CUB_MD5 = "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1", "97eceeb196236b17998738112f37df78"
T0 = time.time()
os.makedirs(ROOT, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE_B64.encode("ascii")))) as z:
    z.extractall(ROOT)
os.chdir(ROOT)
os.makedirs(OUT, exist_ok=True)
NEED = {t for t in ("air", "cars", "cub", "c100") for r in RUNS if f"_{t}_" in r}
meta = {"runs": RUNS, "pack": PACK, "need": sorted(NEED)}


def sh(c):
    print("+", " ".join(c), flush=True)
    return subprocess.run(c).returncode


def find_dir(test):
    """First folder under INPUT for which test(root, dirs, files) holds (Kaggle inputs are read-only: they are linked, not copied)."""
    if not os.path.isdir(INPUT):
        return None
    for root, dirs, files in os.walk(INPUT, followlinks=True):
        dirs.sort()
        if test(root, dirs, files):
            return root
    return None


def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst):
        os.symlink(src, dst)
    return dst


def prep_air():
    hit = find_dir(lambda r, d, f: os.path.basename(r) == "fgvc-aircraft-2013b" and os.path.isdir(r + "/data/images"))
    if hit:
        link(hit, STORE + "/data/aircraft/fgvc-aircraft-2013b")
        src = hit
    else:
        import torchvision
        torchvision.datasets.FGVCAircraft(root=STORE + "/data/aircraft", split="trainval", download=True)
        src = "torchvision download"
    n = len(os.listdir(STORE + "/data/aircraft/fgvc-aircraft-2013b/data/images"))
    assert n == 10000, f"Aircraft has {n} images, expected 10000"
    return f"{src} ({n} images)"


def prep_cub():
    hit = find_dir(lambda r, d, f: os.path.basename(r) == "CUB_200_2011" and "images.txt" in f and "images" in d)
    if hit:
        link(hit, STORE + "/data/cub/CUB_200_2011")
        src = hit
    else:
        import tarfile, urllib.request
        os.makedirs(STORE + "/data/cub", exist_ok=True)
        hit_tgz = find_dir(lambda r, d, f: "CUB_200_2011.tgz" in f)
        if hit_tgz:
            tgz, rm_tgz, src = hit_tgz + "/CUB_200_2011.tgz", False, f"{hit_tgz} (md5 ok)"
        else:
            tgz, rm_tgz, src = STORE + "/data/cub/CUB_200_2011.tgz", True, "data.caltech.edu (md5 ok)"
            urllib.request.urlretrieve(CUB_URL, tgz)
        h = hashlib.md5()
        with open(tgz, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 20), b""):
                h.update(b)
        assert h.hexdigest() == CUB_MD5, f"CUB tgz md5 {h.hexdigest()} != {CUB_MD5}"
        with tarfile.open(tgz) as tar:
            tar.extractall(STORE + "/data/cub")
        if rm_tgz:
            os.remove(tgz)
    with open(STORE + "/data/cub/CUB_200_2011/images.txt") as fh:
        n = sum(1 for x in fh if x.strip())
    assert n == 11788, f"CUB images.txt has {n} rows, expected 11788"
    return f"{src} ({n} images)"


def prep_cars():
    hit = find_dir(lambda r, d, f: "anno_train.csv" in f and "anno_test.csv" in f and os.path.isdir(r + "/car_data/car_data/train"))
    assert hit, ("Stanford Cars is not under " + INPUT + ": attach the Kaggle repack (anno_train.csv, anno_test.csv, car_data/car_data/{train,test}) "
                 "to the kernel (kaggle_v8f.py --cars_dataset)")
    link(hit, STORE + "/data/cars")
    with open(hit + "/anno_train.csv") as fh:
        n = sum(1 for x in fh if x.strip())
    assert n == 8144, f"Cars anno_train.csv has {n} rows, expected 8144"
    return f"{hit} ({n} train rows)"


def prep_c100():
    import torchvision
    os.makedirs(STORE + "/data/cifar100", exist_ok=True)
    n = [len(torchvision.datasets.CIFAR100(root=STORE + "/data/cifar100", train=t, download=True)) for t in (True, False)]
    assert n == [50000, 10000], n
    return f"torchvision download ({n[0]} + {n[1]} images)"


rc, err = 1, ""
try:
    if DRY:
        for t, f in (("air", prep_air), ("cub", prep_cub), ("cars", prep_cars), ("c100", prep_c100)):
            if t in NEED and os.environ.get("V8F_DRY_DATA") == "1":
                print("[DATA]", t, f(), flush=True)
        rc = sh([sys.executable, "-u", "run_jobs.py", "--pack", PACK, "--runs", ",".join(RUNS), "--store", STORE, "--out", OUT, "--dry_run"])
        sys.exit(rc)
    sh([sys.executable, "-m", "pip", "install", "-q", "loguru"])
    import torch, torchvision
    names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    meta.update(gpus=names, torch=torch.__version__, torchvision=torchvision.__version__, cpus=os.cpu_count())
    print("[KAGGLE]", meta, flush=True)
    assert names, "no GPU in this session: turn the accelerator on"
    for t, f in (("air", prep_air), ("cub", prep_cub), ("cars", prep_cars), ("c100", prep_c100)):
        if t in NEED:
            meta["data_" + t] = f()
            print("[DATA]", t, meta["data_" + t], flush=True)
    os.environ["TORCH_HOME"] = STORE + "/torch-cache"
    torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", trust_repo=True)
    hub = STORE + "/torch-cache/hub"
    assert os.path.isfile(hub + "/facebookresearch_dinov2_main/hubconf.py") and os.path.isfile(hub + "/checkpoints/dinov2_vitb14_pretrain.pth"), os.listdir(hub)
    meta["setup_min"] = round((time.time() - T0) / 60, 1)
    json.dump(meta, open(OUT + "/kaggle_meta.json", "w"), indent=1)
    g = len(names)
    rc = sh([sys.executable, "-u", "run_jobs.py", "--pack", PACK, "--runs", ",".join(RUNS), "--store", STORE, "--out", OUT, "--jobs", str(min(2, g)),
             "--gpus", ",".join(str(i) for i in range(min(2, g))), "--slow", "3.0", "--num_workers", "2",
             "--deadline_min", str(DEADLINE_MIN - meta["setup_min"]), "--est_factor", "1.7", "--done_file", OUT + "/done.txt"])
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
    assert (work / "sowf_a6000" / "train_bacon_v8.py").is_file() and (work / "sowf_a6000" / "train_simgcd_v8.py").is_file() and (work / "sowf_a6000" / "proto_evidence.py").is_file(), \
        f"no v8 worktree at {work}: run 01_make_worktree.py first"
    sdir = work / "data_uq_idxs_bacon"
    splits = sorted(p for p in sdir.iterdir() if p.is_dir() and p.name in SPLIT_PREFIXES) if sdir.is_dir() else []
    for pre in ("aircraft", "cub200", "cars196", "cifar100"):
        assert any(p.name.startswith(pre) for p in splits), f"no {pre} split under {sdir}"
    buf, n = io.BytesIO(), 0
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in ("run_jobs.py", "modal_v8.py"):
            z.write(HERE / f, f)
            n += 1
        for root, dirs, files in os.walk(work):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not (Path(root) == work and d == "data_uq_idxs_bacon"))
            for f in sorted(files):
                if f.endswith(".py") or (f.endswith(".pkl") and "ssb_splits" in root):
                    p = Path(root) / f
                    z.write(p, "worktree_v8/" + p.relative_to(work).as_posix())
                    n += 1
        for sp in splits:
            for p in sorted(sp.iterdir()):
                z.write(p, "worktree_v8/" + p.relative_to(work).as_posix())
                n += 1
    raw = buf.getvalue()
    b64 = base64.b64encode(raw).decode("ascii")
    print(f"[bundle] {n} files, splits {[p.name for p in splits]}, {len(raw) / 1024:.0f} KB zipped, {len(b64) / 1024:.0f} KB as text")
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


def build(kernel, user, work, machine, cars_dataset, push):
    pack, runs = PLAN[kernel]
    m = _load_modal_v8()
    allowed = {j["run_name"] for j in m.PACKS[pack]}
    bad = [r for r in runs if r not in allowed]
    assert not bad, f"not in pack {pack}: {bad}"
    text = KERNEL.replace("__RUNS_LIST__", json.dumps(runs)).replace("__RUNS__", ", ".join(runs)).replace("__PACK__", pack).replace("__B64__", bundle(work))
    compile(text, "run_script.py", "exec")
    slug = f"v11-pt-k{kernel}"
    d = HERE / "build_kaggle_v11" / slug
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "run_script.py").write_text(text, encoding="utf-8")
    need_cars = any("_cars_" in r for r in runs)
    need_cub = any("_cub_" in r for r in runs)
    ds_list = ([cars_dataset] if need_cars and cars_dataset else []) + ([CUB_DATASET] if need_cub and CUB_DATASET else [])
    meta = {"id": f"{user}/{slug}", "title": f"v11 pt k{kernel}", "code_file": "run_script.py", "language": "python", "kernel_type": "script",
            "is_private": "true", "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true",
            "dataset_sources": ds_list, "competition_sources": [], "kernel_sources": []}
    if machine:
        meta["machine_shape"] = machine
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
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
    ap.add_argument("--kernel", type=int, default=-1, help="see `plan`: round 1 now, the others as score_r11.py says")
    ap.add_argument("--user", default="")
    ap.add_argument("--work", default=str(HERE / "worktree_v8"))
    ap.add_argument("--machine", default="NvidiaTeslaT4", help='Kaggle machine shape; "" leaves it to Kaggle')
    ap.add_argument("--cars_dataset", default=CARS_DATASET, help="Kaggle dataset <owner>/<slug> with the Stanford Cars repack")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--ref", default="", help="<user>/<slug> for fetch")
    ap.add_argument("--dst", default=str(HERE / "runs_r11" / "kaggle"))
    ap.add_argument("--fake_input", default="", help="dry only: a folder that stands for /kaggle/input, to test how the data are found")
    a = ap.parse_args()
    if a.cmd == "plan":
        m = _load_modal_v8()
        for k, (pack, rs) in PLAN.items():
            names = {j["run_name"] for j in m.PACKS[pack]}
            assert all(r in names for r in rs)
            print(f"kernel {k} ({pack}): {', '.join(rs)}")
        allr = [r for _, rs in PLAN.values() for r in rs]
        assert sorted(allr) == sorted(j["run_name"] for q in ("kaggle_v11", "kaggle_v11_c100", "kaggle_v11_sim", "kaggle_v11_confirm") for j in m.PACKS[q]) and len(set(allr)) == len(allr), "plan and pack differ"
        print(f"push now, in this order: kernels {ROUND}; the others wait for the ROUND 1 line of score_r11.py")
        return
    if a.cmd == "fetch":
        tmp = Path(a.dst) / ("_dl_" + a.ref.replace("/", "_"))
        tmp.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(["kaggle", "kernels", "output", a.ref, "-p", str(tmp)], capture_output=True, text=True)
        print((r.stdout or "") + (r.stderr or ""))
        got = []
        for sm in tmp.rglob("summary.json"):
            run = sm.parent
            dst = Path(a.dst) / run.name
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(run, dst)
            got.append(run.name)
        for f in list(tmp.rglob("kaggle_meta.json")) + list(tmp.rglob("done.txt")):
            print(f.name, ":", f.read_text(encoding="utf-8").strip()[:600])
        print("runs with summary.json:", got or "none (look in", tmp, "for run.log and the kernel log)")
        return
    assert a.kernel in PLAN, f"--kernel must be one of {sorted(PLAN)}"
    d = build(a.kernel, a.user or ("dry" if a.cmd == "dry" else kaggle_user()), Path(a.work).resolve(), a.machine, a.cars_dataset, a.push and a.cmd == "build")
    if a.cmd == "dry":
        tmp = d / "_dry"
        env = dict(os.environ, V8E_DRY="1", V8E_WORK=str(tmp), V8E_STORE=str(tmp / "store"))
        if a.fake_input:
            env.update(V8F_INPUT=str(Path(a.fake_input).resolve()), V8F_DRY_DATA="1")
        sys.exit(subprocess.run([sys.executable, str(d / "run_script.py")], env=env).returncode)


if __name__ == "__main__":
    main()
