"""Kaggle side of step 14: does training with the new groups (mng_group.py) help, and does a slower backbone help on ImageNet-100-LT and CIFAR-100-LT?
Same T4 x2 and same way of running as kaggle_v12.py and kaggle_v13.py. The plain BaCon runs it is compared with exist already (steps 8 and 13), except CIFAR-100-LT at
imbalance 100 (kernel 9). CIFAR-100-LT has imbalance 100 here (c100ir100), as in the papers of BaCon and LTL; steps 10 to 12 had 50 (c100).

  python kaggle_v14.py plan
  python kaggle_v14.py dry --kernel 1                        (no GPU: prints the commands)
  python kaggle_v14.py build --kernel 0 --push [--user U]    (0 = smoke first, then 1-20, at most two at a time on one account; 21 after the SelEx smoke run)
  python kaggle_v14.py fetch --ref <user>/<slug> --dst runs_r14\\kaggle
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
IN100_DATASET, HERB_DATASET = "minhtmnguyntrn/imagenet100-cmc", "parkjohnychae/herbarium-2019"  # the sources of step 13
CARS_DATASET, CUB_DATASET = "jutrera/stanford-car-dataset-by-classes-folder", "veeralakrishna/200-bird-species-with-11788-images"  # the sources of step 12
SKIP_DIRS = {"__pycache__", ".git", "build_kaggle_sowf", "build_kaggle_v8", "build_kaggle_v8f", "build_kaggle_v9", "build_kaggle_v10", "build_kaggle_v11", "build_kaggle_v12", "build_kaggle_v12b", "build_kaggle_v13", "build_kaggle_v14", "outputs", "dev_outputs", "log", "tests", "docs",
             "assets", "scripts", "tools", "splits", "venv", ".venv", "kaggle_out", "claude"}
SPLIT_FILES = ("imageNet_100_LT_train_cmc.txt", "ImageNet_100_test_cmc.txt", "imageNet_100_LT_train.txt", "ImageNet_100_test.txt")

SPLIT_DIRS = {"air": ("aircraft_ssb_k50_imb10", "aircraft_k80_imb10"), "cub": ("cub200_ssb_k100_imb10", "cub200_k100_imb10"),
              "cars": ("cars196_ssb_k98_imb10", "cars196_k98_imb10"), "c100": ("cifar100_k80_imb50",), "c100ir100": ("cifar100_k80_imb100",)}
SETS = ("in100", "herb", "c100", "c100ir100", "cars", "air", "cub")


def make_plan():
    r = lambda t, s, *arms: [f"v14_{t}_s{s}_{50 if t == 'herb' else 100}ep_{a}" for a in arms]
    k, b, c, z = "kaggle_v14", "kaggle_v14_base", "c100ir100", "kaggle_v14_last"
    return {0: ("v14_smoke", ["v14_smoke_in100_s0_2ep_m0sr", "v14_smoke_c100ir100_s0_2ep_m0s_slow", "v14_smoke_cub_s0_2ep_m1r"]),
            # new groups in the loss from epoch 0 (e); r = they also replace BaCon's own pseudo-label contrastive loss
            1: (k, r("in100", 0, "pt14e", "pt14er")), 2: (k, r("in100", 1, "pt14e", "pt14er")), 3: (k, r(c, 0, "pt14e", "pt14er")), 4: (k, r(c, 1, "pt14e", "pt14er")),
            # backbone learning rate x 0.1: plain BaCon (slow) and with the loss
            5: (k, r("in100", 0, "slow", "pt14ers")), 6: (k, r("in100", 1, "slow", "pt14ers")), 7: (k, r(c, 0, "slow", "pt14ers")), 8: (k, r(c, 1, "slow", "pt14ers")),
            # plain BaCon at imbalance 100: every rule on CIFAR-100-LT needs it
            9: (k, r(c, 0, "bacon") + r(c, 1, "bacon")),
            10: (k, r("herb", 0, "pt14", "pt14r")), 11: (k, r("herb", 1, "pt14", "pt14r")),
            12: (k, r("in100", 0, "pt14es") + r("in100", 1, "pt14es")), 13: (k, r(c, 0, "pt14es") + r(c, 1, "pt14es")),
            # the second host, plain and with the slower backbone
            14: (b, r("in100", 0, "simgcdslow") + r("in100", 1, "simgcdslow")), 15: (b, [x for s in (0, 1) for x in r(c, s, "simgcd", "simgcdslow")]),
            16: (k, r("cars", 0, "pt14", "pt14r") + r("air", 0, "pt14", "pt14r") + r("cub", 0, "pt14", "pt14r")),
            17: (k, r("cars", 1, "pt14", "pt14r") + r("air", 1, "pt14", "pt14r") + r("cub", 1, "pt14", "pt14r")),
            # baselines needed for the tables whatever wins
            18: ("kaggle_v12_sim", [f"v12_{t}_s{s}_100ep_simgcd" for s in (0, 1, 2) for t in ("cars", "air")]),
            19: (k, r(c, 2, "bacon")), 20: (b, r(c, 2, "simgcd")),
            21: (b, [f"v14_{c}_s{s}_20ep_selex" for s in (0, 1, 2)]),  # only after the SelEx smoke run of step 12 (v12 k0) is fine
            # last round, request yeu_cau_agent_buoc15.md
            22: (z, r("in100", 2, "simgcdslow") + r(c, 2, "simgcdslow")),
            **{23 + s: (z, [x for t in ("cars", "air", "cub") for x in r(t, s, "slow", "simgcdslow")]) for s in (0, 1, 2)},
            26: (z, r("herb", 0, "slow", "simgcdslow")),
            **{27 + s: (z, r("in100", s, "dino1") + r(c, s, "dino1")) for s in (0, 1, 2)}}

PLAN = make_plan()

KERNEL = r'''# ProtoTail v14 (step 14, no SW-GCD, no PLDA) Kaggle runner: __RUNS__
import base64, hashlib, io, json, os, shutil, subprocess, sys, time, zipfile
RUNS = __RUNS_LIST__
PACK = "__PACK__"
DRY = os.environ.get("V8E_DRY") == "1"
BUNDLE_B64 = """__B64__"""
WORK = os.environ.get("V8E_WORK", "/kaggle/working")
INPUT = os.environ.get("V8F_INPUT", "/kaggle/input")
ROOT, OUT, STORE = WORK + "/v8f_code", WORK + "/v8_out", os.environ.get("V8E_STORE", "/tmp/v8f_store")
DEADLINE_MIN = 680  # everything, data included, ends after 11 h 20 min; Kaggle's limit is 12 h
CUB_URL, CUB_MD5 = "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1", "97eceeb196236b17998738112f37df78"
T0 = time.time()
os.makedirs(ROOT, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE_B64.encode("ascii")))) as z:
    z.extractall(ROOT)
os.chdir(ROOT)
os.makedirs(OUT, exist_ok=True)
NEED = [t for t in ("in100", "herb", "c100", "c100ir100", "cars", "air", "cub") if any(f"_{t}_" in r for r in RUNS)]
meta = {"runs": RUNS, "pack": PACK, "need": NEED}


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
                 "to the kernel (dataset jutrera/stanford-car-dataset-by-classes-folder)")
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


def prep(t):
    if t in ("c100", "c100ir100", "cars", "air", "cub"):
        return {"c100": prep_c100, "c100ir100": prep_c100, "cars": prep_cars, "air": prep_air, "cub": prep_cub}[t]()
    r = subprocess.run([sys.executable, "-u", "cache_images.py", "--set", t, "--input", INPUT, "--store", STORE, "--work", "worktree_v8"], capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-3000:], flush=True)
    line = [x for x in r.stdout.splitlines() if x.startswith("[CACHE]")]
    assert r.returncode == 0 and line, f"data of {t} could not be prepared"
    return json.loads(line[-1][8:])


def slim():
    """Herbarium: Test is D_U, so the second copy is dropped (score_mng.py knows), and so are the features saved in the middle of training."""
    import numpy as np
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
        rc = sh([sys.executable, "-u", "run_jobs.py", "--pack", PACK, "--runs", ",".join(RUNS), "--store", STORE, "--out", OUT, "--dry_run"])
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
    if any(r.endswith("_dino1") for r in RUNS):  # once here, so that two runs do not download it at the same time
        torch.hub.load("facebookresearch/dino:main", "dino_vitb16", trust_repo=True)
        print("[DATA] DINO ViT-B/16 downloaded", flush=True)
    hub = STORE + "/torch-cache/hub"
    assert os.path.isfile(hub + "/facebookresearch_dinov2_main/hubconf.py") and os.path.isfile(hub + "/checkpoints/dinov2_vitb14_pretrain.pth"), os.listdir(hub)
    meta["setup_min"] = round((time.time() - T0) / 60, 1)
    json.dump(meta, open(OUT + "/kaggle_meta.json", "w"), indent=1)
    g = len(names)
    rc = sh([sys.executable, "-u", "run_jobs.py", "--pack", PACK, "--runs", ",".join(RUNS), "--store", STORE, "--out", OUT, "--jobs", str(min(2, g)),
             "--gpus", ",".join(str(i) for i in range(min(2, g))), "--slow", "3.0", "--num_workers", "2",
             "--deadline_min", str(DEADLINE_MIN - meta["setup_min"]), "--est_factor", "1.7", "--done_file", OUT + "/done.txt", "--live"])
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


def bundle(work: Path, runs) -> str:
    assert (work / "sowf_a6000" / "train_bacon_v8.py").is_file() and (work / "sowf_a6000" / "train_simgcd_v8.py").is_file() and (work / "sowf_a6000" / "train_selex_killtest.py").is_file() and (work / "sowf_a6000" / "mng_group.py").is_file(), \
        f"no v8 worktree at {work}: run 01_make_worktree.py first"
    need = [t for t in SETS if any(f"_{t}_" in r for r in runs)]
    splits = [work / "splits" / "imagenet100" / f for f in SPLIT_FILES] if "in100" in need else []
    assert all(p.is_file() for p in splits), f"the ImageNet-100-LT lists are missing in {work}"
    assert "herb" not in need or (work / "data" / "ssb_splits" / "herbarium_19_class_splits.pkl").is_file(), f"the Herbarium class split is missing in {work}"
    for t in need:
        if t in SPLIT_DIRS:
            hit = [work / "data_uq_idxs_bacon" / d for d in SPLIT_DIRS[t] if (work / "data_uq_idxs_bacon" / d).is_dir()]
            assert hit, f"no split of {t} under {work / 'data_uq_idxs_bacon'}"
            splits += [f for d in hit for f in sorted(d.iterdir()) if f.is_file()]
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


def build(kernel, user, work, machine, push):
    pack, runs = PLAN[kernel]
    m = _load_modal_v8()
    allowed = {j["run_name"] for j in m.PACKS[pack]}
    bad = [r for r in runs if r not in allowed]
    assert not bad, f"not in pack {pack}: {bad}"
    text = KERNEL.replace("__RUNS_LIST__", json.dumps(runs)).replace("__RUNS__", ", ".join(runs)).replace("__PACK__", pack).replace("__B64__", bundle(work, runs))
    compile(text, "run_script.py", "exec")
    slug = f"v14-pt-k{kernel}"
    d = HERE / "build_kaggle_v14" / slug
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "run_script.py").write_text(text, encoding="utf-8")
    ds_list = [d for t, d in (("in100", IN100_DATASET), ("herb", HERB_DATASET), ("cars", CARS_DATASET), ("cub", CUB_DATASET)) if any(f"_{t}_" in r for r in runs)]
    meta = {"id": f"{user}/{slug}", "title": f"v14 pt k{kernel}", "code_file": "run_script.py", "language": "python", "kernel_type": "script",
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
    ap.add_argument("--kernel", type=int, default=-1, help="0 = smoke, 1-16 = the runs, see `plan`")
    ap.add_argument("--user", default="")
    ap.add_argument("--work", default=str(HERE / "worktree_v8"))
    ap.add_argument("--machine", default="NvidiaTeslaT4", help='Kaggle machine shape; "" leaves it to Kaggle')
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--ref", default="", help="<user>/<slug> for fetch")
    ap.add_argument("--dst", default=str(HERE / "runs_r14" / "kaggle"))
    ap.add_argument("--fake_input", default="", help="dry only: a folder that stands for /kaggle/input, to test how the data are found")
    a = ap.parse_args()
    if a.cmd == "plan":
        m = _load_modal_v8()
        tot = 0.0
        for k, (pack, rs) in PLAN.items():
            w = [0.0, 0.0]
            for r in rs:  # two GPUs, one run on each, 1.7 = T4 against the Modal estimate
                w[w.index(min(w))] += next(j for j in m.PACKS[pack] if j["run_name"] == r)["minutes"] * 1.7 / 60
            tot += max(w)
            print(f"kernel {k} ({pack}): {', '.join(rs)}   ~{max(w):.1f} h")
        allr = [r for _, rs in PLAN.values() for r in rs]
        assert len(set(allr)) == len(allr), "a run is planned twice"
        print(f"{len(allr) - 3} runs, about {tot:.0f} h of Kaggle sessions")
        return
    if a.cmd == "fetch":
        tmp = Path(a.dst) / ("_dl_" + a.ref.replace("/", "_"))
        tmp.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(["kaggle", "kernels", "output", a.ref, "-p", str(tmp)], capture_output=True, text=True)
        print((r.stdout or "") + (r.stderr or ""))
        got = []
        for sm in list(tmp.rglob("summary.json")):
            run = sm.parent
            if not run.is_dir():
                continue
            dst = Path(a.dst) / run.name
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
    d = build(a.kernel, a.user or ("dry" if a.cmd == "dry" else kaggle_user()), Path(a.work).resolve(), a.machine, a.push and a.cmd == "build")
    if a.cmd == "dry":
        tmp = d / "_dry"
        env = dict(os.environ, V8E_DRY="1", V8E_WORK=str(tmp), V8E_STORE=str(tmp / "store"))
        if a.fake_input:
            env.update(V8F_INPUT=str(Path(a.fake_input).resolve()), V8F_DRY_DATA="1")
        sys.exit(subprocess.run([sys.executable, str(d / "run_script.py")], env=env).returncode)


if __name__ == "__main__":
    main()
