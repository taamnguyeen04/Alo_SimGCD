"""Kaggle side of step 7 (v8e): pack kaggle_c100 of modal_v8.py on Kaggle GPUs, with exactly the Modal commands (through run_jobs.py).
One kernel = up to two runs, one per GPU (Kaggle "GPU T4 x2"). If the kernel gets one GPU, it runs only the first run and says so.
Everything below runs on the laptop; it only builds a kernel folder and calls the kaggle CLI of the account that is active.

  python kaggle_v8.py plan                                   (the 8 kernels of pack kaggle_c100, in the order to push them)
  python kaggle_v8.py build --kernel 1 [--push]              (kernel 1 of the plan; --push sends it with `kaggle kernels push`)
  python kaggle_v8.py build --runs a,b --name my-name        (any runs of the pack)
  python kaggle_v8.py dry --kernel 1                         (runs the kernel script here with no GPU: unpack, check, print the commands)
  python kaggle_v8.py fetch --ref <user>/<slug> --dst runs_r7\\kaggle   (downloads the outputs; the run folders land in dst)

The kernel downloads CIFAR-100 (torchvision) and DINOv2 ViT-B/14 (torch.hub) itself, so internet must be on (it is, in the metadata).
Outputs on Kaggle: /kaggle/working/v8_out/<run>/{summary.json, final_features.npz, epoch_curve.csv, run.log}, kaggle_meta.json, done.txt.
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
PACK = "kaggle_c100"
SKIP_DIRS = {"__pycache__", ".git", "build_kaggle_sowf", "build_kaggle_v8", "outputs", "dev_outputs", "log", "tests", "docs", "assets",
             "scripts", "tools", "splits", "venv", ".venv", "kaggle_out", "claude"}
# base and ood of one seed share a kernel (same machine), then the new arms
PLAN = [[f"v8e_c100_s{s}_100ep_base", f"v8e_c100_s{s}_100ep_ood"] for s in (0, 1, 2)] + \
       [[f"v8e_c100_s{s}_100ep_agree", f"v8e_c100_s{s}_100ep_oodm"] for s in (0, 1, 2)] + \
       [["v8e_c100_s0_100ep_agreem", "v8e_c100_s1_100ep_agreem"], ["v8e_c100_s2_100ep_agreem"]]

KERNEL = r'''# ProtoTail v8e (step 7) Kaggle runner: __RUNS__
import base64, io, json, os, shutil, subprocess, sys, zipfile
RUNS = __RUNS_LIST__
PACK = "__PACK__"
DRY = os.environ.get("V8E_DRY") == "1"
BUNDLE_B64 = """__B64__"""
WORK = os.environ.get("V8E_WORK", "/kaggle/working")
ROOT, OUT, STORE = WORK + "/v8e_code", WORK + "/v8_out", os.environ.get("V8E_STORE", "/tmp/v8e_store")
os.makedirs(ROOT, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE_B64.encode("ascii")))) as z:
    z.extractall(ROOT)
os.chdir(ROOT)
os.makedirs(OUT, exist_ok=True)


def sh(c):
    print("+", " ".join(c), flush=True)
    return subprocess.run(c).returncode


if DRY:
    rc = sh([sys.executable, "-u", "run_jobs.py", "--pack", PACK, "--runs", ",".join(RUNS), "--store", STORE, "--out", OUT, "--dry_run"])
    sys.exit(rc)
sh([sys.executable, "-m", "pip", "install", "-q", "loguru"])
import torch, torchvision
names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print("[KAGGLE] gpus:", names, "torch", torch.__version__, "torchvision", torchvision.__version__, flush=True)
assert names, "no GPU in this session: turn the accelerator on"
os.makedirs(STORE + "/data/cifar100", exist_ok=True)
torchvision.datasets.CIFAR100(root=STORE + "/data/cifar100", train=True, download=True)
os.environ["TORCH_HOME"] = STORE + "/torch-cache"
torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", trust_repo=True)
hub = STORE + "/torch-cache/hub"
assert os.path.isfile(hub + "/facebookresearch_dinov2_main/hubconf.py") and os.path.isfile(hub + "/checkpoints/dinov2_vitb14_pretrain.pth"), os.listdir(hub)
runs = RUNS[: len(names)]
meta = {"gpus": names, "runs": runs, "not_run_one_gpu": RUNS[len(names):], "torch": torch.__version__}
json.dump(meta, open(OUT + "/kaggle_meta.json", "w"), indent=1)
print("[KAGGLE]", meta, flush=True)
rc = sh([sys.executable, "-u", "run_jobs.py", "--pack", PACK, "--runs", ",".join(runs), "--store", STORE, "--out", OUT, "--jobs", str(len(runs)),
         "--gpus", ",".join(str(i) for i in range(len(runs))), "--slow", "1.0", "--num_workers", "2", "--done_file", OUT + "/done.txt"])
shutil.rmtree(ROOT, ignore_errors=True)
print(open(OUT + "/done.txt").read() if os.path.isfile(OUT + "/done.txt") else "no done.txt", flush=True)
sys.exit(rc)
'''


def pack_runs():
    class _NoModal(types.ModuleType):
        def __getattr__(self, name):
            return self

        def __call__(self, *a, **k):
            return a[0] if len(a) == 1 and callable(a[0]) and not k else self

    sys.modules["modal"] = _NoModal("modal")
    sys.path.insert(0, str(HERE))
    import modal_v8
    return [j["run_name"] for j in modal_v8.PACKS[PACK]]


def bundle(work: Path) -> str:
    assert (work / "sowf_a6000" / "train_bacon_v8.py").is_file() and (work / "sowf_a6000" / "proto_evidence.py").is_file(), \
        f"no v8e worktree at {work}: run 01_make_worktree.py first"
    split = work / "data_uq_idxs_bacon" / "cifar100_k80_imb50"
    assert split.is_dir(), f"missing {split}"
    buf, n = io.BytesIO(), 0
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in ("run_jobs.py", "modal_v8.py"):
            z.write(HERE / f, f)
            n += 1
        for root, dirs, files in os.walk(work):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not (Path(root) == work and d == "data_uq_idxs_bacon")]
            for f in files:
                if f.endswith(".py"):
                    p = Path(root) / f
                    z.write(p, "worktree_v8/" + p.relative_to(work).as_posix())
                    n += 1
        for p in sorted(split.iterdir()):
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


def build(runs, name, user, work, machine, push):
    allowed = set(pack_runs())
    bad = [r for r in runs if r not in allowed]
    assert not bad, f"not in pack {PACK}: {bad}"
    text = KERNEL.replace("__RUNS_LIST__", json.dumps(runs)).replace("__RUNS__", ", ".join(runs)).replace("__PACK__", PACK).replace("__B64__", bundle(work))
    compile(text, "run_script.py", "exec")
    slug = ("v8e-" + name).lower().replace("_", "-")[:50].strip("-")
    d = HERE / "build_kaggle_v8" / slug
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    (d / "run_script.py").write_text(text, encoding="utf-8")
    meta = {"id": f"{user}/{slug}", "title": f"v8e {name}"[:50], "code_file": "run_script.py", "language": "python", "kernel_type": "script",
            "is_private": "true", "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true",
            "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
    if machine:
        meta["machine_shape"] = machine
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[built] {d}\n  kernel {meta['id']}  runs {runs}")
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
    ap.add_argument("--kernel", type=int, default=0, help="number in the plan (1-8)")
    ap.add_argument("--runs", default="")
    ap.add_argument("--name", default="")
    ap.add_argument("--user", default="")
    ap.add_argument("--work", default=str(HERE / "worktree_v8"))
    ap.add_argument("--machine", default="NvidiaTeslaT4", help='Kaggle machine shape; "" leaves it to Kaggle')
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--ref", default="", help="<user>/<slug> for fetch")
    ap.add_argument("--dst", default=str(HERE / "runs_r7" / "kaggle"))
    a = ap.parse_args()
    if a.cmd == "plan":
        pr = set(pack_runs())
        for i, rs in enumerate(PLAN, 1):
            assert all(r in pr for r in rs)
            print(f"kernel {i}: {', '.join(rs)}")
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
            print(f.name, ":", f.read_text(encoding="utf-8").strip()[:400])
        print("runs with summary.json:", got or "none (look in", tmp, "for run.log)")
        return
    runs = PLAN[a.kernel - 1] if a.kernel else [r for r in a.runs.split(",") if r]
    assert runs, "give --kernel or --runs"
    name = a.name or (f"c100-k{a.kernel}" if a.kernel else runs[0].replace("v8e_", ""))
    d = build(runs, name, a.user or ("dry" if a.cmd == "dry" else kaggle_user()), Path(a.work).resolve(), a.machine, a.push and a.cmd == "build")
    if a.cmd == "dry":
        tmp = d / "_dry"
        env = dict(os.environ, V8E_DRY="1", V8E_WORK=str(tmp), V8E_STORE=str(tmp / "store"))
        sys.exit(subprocess.run([sys.executable, str(d / "run_script.py")], env=env).returncode)


if __name__ == "__main__":
    main()
