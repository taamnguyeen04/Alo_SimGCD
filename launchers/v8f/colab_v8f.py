r"""Step 8 (v8f) on Colab: run one kernel of kaggle_v8f.PLAN (same run names, same commands) on a Colab GPU through the Colab CLI,
driven from this laptop (no GPU is used here). Copied from v8d/colab_v8.py; changes for v8f:
  - --kernel k picks the runs of kaggle_v8f.PLAN[k] (0 = smoke, 1-6 = the real kernels), so a kernel that fails on Colab can be
    pushed to Kaggle under the same number with no other change;
  - Aircraft is downloaded on the VM with torchvision (10000 images checked), CUB and Cars come from the v8d data_parts;
  - asking for a GPU: several tries with a wait between them, several GPU kinds, and a check of `colab sessions` after a timeout;
    when no GPU is given the script exits with code 3 and the line "[vm] NO_GPU", so the caller can move the kernel to Kaggle;
  - run_jobs gets --deadline_min, so no run is started that cannot finish before --max_hours.

  python colab_v8f.py run --kernel 0 --parts ..\v8d\data_parts --session v8f-a --keep [--config <Colab CLI config json>]
  python colab_v8f.py run --kernel 1 --parts ..\v8d\data_parts --session v8f-a          (same VM as the smoke)
  python colab_v8f.py run --kernel 4 --parts ..\v8d\data_parts --session v8f-b          (a second VM, if Colab gives one)

Same pattern as sowf_a6000/colab_pack5_ijcai_step23.py: the runs are started detached on the VM and the laptop polls every 90 s
(the polls also keep the VM alive), downloads each finished run at once and stops the VM at the end (unless --keep).
Re-running the same command resumes: runs whose files are already in --out are never run again.
The laptop must stay awake and online while step 2 or 3 runs.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE, STORE, OUT, PARTS = "/content/v8f", "/content/store", "/content/out", "/content/parts"
LOGS = OUT + "/_logs"
FILES = ("summary.json", "epoch_curve.csv", "final_features.npz", "run.log")
IGNORE_DIRS = {"dev_outputs", "__pycache__", ".git", "venv", ".venv", "outputs", "kaggle_out", "claude", "log"}
IGNORE_EXT = (".pth", ".npz", ".pyc")
HDR = f"CODE, STORE, OUT, LOGS, PARTS = {CODE!r}, {STORE!r}, {OUT!r}, {LOGS!r}, {PARTS!r}\n"

# Runs both here and on the VM, so that the data on the VM is checked file by file against the copy packed here.
FP_SRC = r'''
import hashlib, os
def skip(name):
    return name.startswith(".") or name in ("Thumbs.db", "desktop.ini")
def data_files(root, kind):
    base = os.path.join(root, "CUB_200_2011") if kind == "cub" else root
    top = ("images.txt", "image_class_labels.txt", "train_test_split.txt", "classes.txt")
    rows = []
    for d, ds, fs in os.walk(base):
        ds[:] = sorted(x for x in ds if not skip(x))
        for f in fs:
            if skip(f):
                continue
            p = os.path.join(d, f)
            rel = os.path.relpath(p, base).replace(os.sep, "/")
            if kind != "cub" or rel.startswith("images/") or rel in top:
                rows.append((rel, os.path.getsize(p)))
    return sorted(rows)
def fingerprint(root, kind):
    rows = data_files(root, kind)
    text = "\n".join(f"{r}\t{s}" for r, s in rows)
    return {"files": len(rows), "bytes": sum(s for _, s in rows), "sha1": hashlib.sha1(text.encode("utf-8")).hexdigest()}
'''
exec(FP_SRC)

STATE = r'''
import os, json, glob
pid = int(open(LOGS + "/runner.pid").read()) if os.path.isfile(LOGS + "/runner.pid") else 0
alive = False
if pid:
    try:
        alive = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        alive = False
done = open(LOGS + "/runner.done").read().strip() if os.path.isfile(LOGS + "/runner.done") else ""
fin = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(OUT + "/*/summary.json"))
log = LOGS + "/runner.log"
tail = open(log, encoding="utf-8", errors="replace").read().splitlines()[-8:] if os.path.isfile(log) else []
print("STATE=" + json.dumps(dict(alive=alive, done=done, finished=fin, tail=tail)))
'''

SETUP = r'''
import os, sys, zipfile, shutil, subprocess, platform
shutil.rmtree(CODE, ignore_errors=True)
zipfile.ZipFile("/content/v8f_bundle.zip").extractall(CODE)
for d in (STORE + "/data", STORE + "/torch-cache/hub", LOGS, PARTS):
    os.makedirs(d, exist_ok=True)
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "loguru"], capture_output=True, text=True)
print("pip install loguru: code", r.returncode, r.stderr[-300:])
import torch, torchvision, numpy
g = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
print("SETUP gpu=%s vram=%.1fGB cpus=%s ram=%.0fGB python=%s torch=%s torchvision=%s numpy=%s" % (
    g.name if g else "NONE", g.total_memory / 2 ** 30 if g else 0, os.cpu_count(), ram, platform.python_version(),
    torch.__version__, torchvision.__version__, numpy.__version__))
'''

DATA = r'''
import json, os
res = {}
for kind in ("cub", "cars"):
    root = STORE + "/data/" + kind
    ok = os.path.isfile(root + "/CUB_200_2011/images.txt") if kind == "cub" else (os.path.isdir(root) and bool(os.listdir(root)))
    res[kind] = fingerprint(root, kind) if ok else None
print("DATA=" + json.dumps(res))
'''

EXTRACT = r'''
import glob, json, os, subprocess
parts = sorted(glob.glob(f"{SRC}/{KIND}.tar.part*"))
print("parts found on the VM:", len(parts))
r = subprocess.run(f"cat {' '.join(parts)} | tar -xf - -C {STORE}/data", shell=True, capture_output=True, text=True)
print("tar code", r.returncode, r.stderr[-500:])
if SRC == PARTS:
    for p in parts:
        os.remove(p)
'''

DINO = r'''
import os, torch
hub = STORE + "/torch-cache/hub"
torch.hub.set_dir(hub)
w = hub + "/checkpoints/dinov2_vitb14_pretrain.pth"
ok = lambda: os.path.isfile(hub + "/facebookresearch_dinov2_main/hubconf.py") and os.path.isfile(w)
if not ok():
    torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", trust_repo=True)
print("DINO=" + ("ok %d bytes" % os.path.getsize(w) if ok() else "missing"))
'''

AIR = r'''
import os
img = STORE + "/data/aircraft/fgvc-aircraft-2013b/data/images"
if not (os.path.isdir(img) and len(os.listdir(img)) == 10000):
    import torchvision
    torchvision.datasets.FGVCAircraft(root=STORE + "/data/aircraft", split="trainval", download=True)
n = len(os.listdir(img)) if os.path.isdir(img) else 0
print("AIR=" + ("ok" if n == 10000 else "bad") + " %d images" % n)
'''

LAUNCH = r'''
import os, subprocess, sys
for f in ("runner.done", "runner.pid"):
    if os.path.isfile(LOGS + "/" + f):
        os.remove(LOGS + "/" + f)
lf = open(LOGS + "/runner.log", "a", encoding="utf-8")
cmd = [sys.executable, "-u", "run_jobs.py", "--pack", PACK, "--runs", RUNS, "--store", STORE, "--out", OUT,
       "--work", CODE + "/worktree_v8", "--jobs", str(JOBS), "--done_file", LOGS + "/runner.done",
       "--deadline_min", str(DEADLINE), "--est_factor", str(EST), "--slow", "2.0"]
p = subprocess.Popen(cmd, cwd=CODE, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
open(LOGS + "/runner.pid", "w").write(str(p.pid))
print("LAUNCHED pid", p.pid)
'''

KILL = r'''
import os, signal, time
pid = int(open(LOGS + "/runner.pid").read())
for s in (signal.SIGTERM, signal.SIGKILL):
    try:
        os.killpg(os.getpgid(pid), s)
    except (OSError, ProcessLookupError):
        pass
    time.sleep(10)
print("KILLED")
'''


class Parts:
    """A file object that writes a stream into numbered parts of at most mb MiB (cub.tar.part000, ...)."""

    def __init__(self, stem, mb):
        self.stem, self.cap, self.i, self.n, self.f = str(stem), int(mb * 2 ** 20), 0, 0, None
        self._next()

    def _next(self):
        if self.f:
            self.f.close()
        self.f = open(f"{self.stem}.part{self.i:03d}", "wb")
        self.i, self.n = self.i + 1, 0

    def write(self, b):
        b = memoryview(b)
        size = len(b)
        while len(b):
            if self.n >= self.cap:
                self._next()
            k = min(len(b), self.cap - self.n)
            self.f.write(b[:k])
            self.n, b = self.n + k, b[k:]
        return size

    def close(self):
        self.f.close()


def pack_data(a):
    src, dst = Path(a.src), Path(a.dst)
    if not (src / "cub" / "CUB_200_2011" / "images.txt").is_file():
        sys.exit(f"missing {src / 'cub' / 'CUB_200_2011' / 'images.txt'}")
    if not (src / "cars").is_dir() or not any((src / "cars").iterdir()):
        sys.exit(f"missing or empty {src / 'cars'}")
    dst.mkdir(parents=True, exist_ok=True)
    fps = {}
    for kind in ("cub", "cars"):
        root = src / kind
        fps[kind] = fingerprint(str(root), kind)
        for old in dst.glob(f"{kind}.tar.part*"):
            old.unlink()
        w = Parts(dst / f"{kind}.tar", a.part_mb)
        n = 0
        with tarfile.open(fileobj=w, mode="w|") as t:
            for d, ds, fs in os.walk(root):
                ds[:] = sorted(x for x in ds if not skip(x))
                for f in sorted(fs):
                    if not skip(f):
                        p = Path(d) / f
                        t.add(str(p), arcname=f"{kind}/{p.relative_to(root).as_posix()}", recursive=False)
                        n += 1
        w.close()
        parts = sorted(dst.glob(f"{kind}.tar.part*"))
        print(f"{kind}: {n} files packed into {len(parts)} parts, {sum(p.stat().st_size for p in parts) / 2 ** 30:.2f} GiB; checked set {fps[kind]}", flush=True)
    (dst / "fingerprint.json").write_text(json.dumps(fps, indent=1), encoding="utf-8")
    print(f"wrote {dst / 'fingerprint.json'}")


def colab(a, args, capture=False, timeout=300):
    cmd = [a.colab] + (["--config", a.config] if a.config else []) + args
    try:
        return subprocess.run(cmd, capture_output=capture, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", "local timeout")


def rexec(a, code, timeout_s=180, retries=3, show=False):
    """Run Python code in the VM's kernel; returns its stdout, or None when it keeps failing."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(HDR + code)
        tmp = f.name
    try:
        for i in range(retries):
            r = colab(a, ["exec", "-s", a.session, "--timeout", str(timeout_s), "-f", tmp], capture=True, timeout=timeout_s + 90)
            if r.returncode == 0:
                if show:
                    print(r.stdout.rstrip(), flush=True)
                return r.stdout
            print(f"[warn] colab exec failed (code {r.returncode}): {(r.stdout or '')[-300:]} {(r.stderr or '')[-300:]}", flush=True)
            time.sleep(10)
        return None
    finally:
        os.remove(tmp)


def grab(out, key):
    for line in (out or "").splitlines():
        if line.startswith(key + "="):
            return line[len(key) + 1:]
    return None


def build_bundle(a):
    work = Path(a.work)
    for f in ("train_bacon_v8.py", "proto_evidence.py"):
        if not (work / "sowf_a6000" / f).is_file():
            sys.exit(f"missing {work / 'sowf_a6000' / f}: run 01_make_worktree.py first")
    zp = Path(tempfile.gettempdir()) / f"{a.session}_v8f_bundle.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for d, ds, fs in os.walk(work):
            ds[:] = sorted(x for x in ds if x not in IGNORE_DIRS)
            for f in sorted(fs):
                if not f.endswith(IGNORE_EXT):
                    p = Path(d) / f
                    z.write(p, "worktree_v8/" + p.relative_to(work).as_posix())
        for f in ("run_jobs.py", "modal_v8.py", "kaggle_v8f.py"):
            z.write(HERE / f, f)
    print(f"[bundle] {zp} {zp.stat().st_size / 2 ** 20:.1f} MiB", flush=True)
    return zp


def ensure_vm(a):
    alive = lambda: "ALIVE" in (rexec(a, "print('ALIVE')", timeout_s=60, retries=1) or "")
    if alive():
        print(f"[vm] reusing session {a.session}", flush=True)
        return
    kinds = [a.gpu] + [g for g in a.fallback.split(",") if g.strip()]
    for t in range(a.alloc_tries):
        for g in kinds:
            colab(a, ["stop", "-s", a.session], capture=True)
            print(f"[vm] try {t + 1}/{a.alloc_tries}: asking Colab for a {g} ...", flush=True)
            r = colab(a, ["new", "-s", a.session, "--gpu", g], timeout=1800)
            if r.returncode == 0:
                print(f"[vm] got {g}", flush=True)
                return
            # a timed-out request can still have been granted on the server
            s = colab(a, ["sessions"], capture=True)
            if a.session in (s.stdout or "") and alive():
                print(f"[vm] the request timed out but session {a.session} exists and answers: using it", flush=True)
                return
        if t + 1 < a.alloc_tries:
            print(f"[vm] no GPU given; waiting {a.alloc_wait_min} min before the next try", flush=True)
            time.sleep(60 * a.alloc_wait_min)
    colab(a, ["stop", "-s", a.session], capture=True)
    print("[vm] NO_GPU: Colab gave no GPU of the kinds " + ",".join(kinds) + "; nothing was run. Move this kernel to Kaggle.", flush=True)
    sys.exit(3)


def fetch(a, run, out):
    d = out / run
    d.mkdir(parents=True, exist_ok=True)
    ok = True
    for f in FILES:
        for i in range(3):
            if colab(a, ["download", "-s", a.session, f"{OUT}/{run}/{f}", str(d / f)], capture=True, timeout=1800).returncode == 0 and (d / f).is_file():
                break
            time.sleep(5)
        else:
            ok = False
    return ok


def run(a):
    sys.path.insert(0, str(HERE))
    import kaggle_v8f
    ks = [int(x) for x in str(a.kernel).split(",") if x.strip()]
    packs = {kaggle_v8f.PLAN[k][0] for k in ks}
    assert len(packs) == 1, "kernel 0 (smoke) cannot be joined with real kernels"
    a.pack, names = packs.pop(), [r for k in ks for r in kaggle_v8f.PLAN[k][1]]
    out = Path(a.out)
    have = lambda n: all((out / n / f).is_file() for f in FILES)
    todo = [n for n in names if not have(n)]
    print(f"[plan] kernel {a.kernel} (pack {a.pack}): {len(names)} runs, {len(names) - len(todo)} already in {out}, {len(todo)} to do: {todo}", flush=True)
    if not todo:
        return
    if a.dry_run:
        return
    zp = build_bundle(a)
    fps = json.loads((Path(a.parts) / "fingerprint.json").read_text(encoding="utf-8"))
    ensure_vm(a)
    t0 = time.time()  # the run budget starts once a GPU is given
    colab(a, ["usage"])
    try:
        st = json.loads(grab(rexec(a, STATE), "STATE") or "{}")
        if not st.get("alive"):
            if colab(a, ["upload", "-s", a.session, str(zp), "/content/v8f_bundle.zip"], timeout=900).returncode != 0:
                sys.exit("[setup] bundle upload failed")
            s = rexec(a, SETUP, timeout_s=600, show=True)
            if not s or "SETUP gpu=" not in s:
                sys.exit("[setup] failed, see above")
            gpu = re.search(r"SETUP gpu=(.*?) vram=", s).group(1)
            if a.gpu not in gpu and not (a.fallback and a.fallback in gpu):
                print(f"[setup] warning: the VM reports {gpu}, not {a.gpu}", flush=True)
            if a.drivemount:
                colab(a, ["drivemount", "-s", a.session], timeout=900)
            have_fp = json.loads(grab(rexec(a, FP_SRC + DATA, timeout_s=600), "DATA") or "{}")
            for kind in ("cub", "cars"):
                if have_fp.get(kind) == fps[kind]:
                    print(f"[data] {kind} already on the VM and identical", flush=True)
                    continue
                if have_fp.get(kind):
                    sys.exit(f"[data] {kind} on the VM differs from the packed copy: {have_fp[kind]} vs {fps[kind]}; stop and report")
                parts = [] if a.vm_parts else sorted(Path(a.parts).glob(f"{kind}.tar.part*"))
                for i, p in enumerate(parts):
                    for k in range(3):
                        print(f"[data] upload {p.name} ({i + 1}/{len(parts)})", flush=True)
                        if colab(a, ["upload", "-s", a.session, str(p), f"{PARTS}/{p.name}"], timeout=3600).returncode == 0:
                            break
                        time.sleep(15)
                    else:
                        sys.exit(f"[data] upload of {p.name} failed 3 times; try a smaller --part_mb in pack-data")
                rexec(a, f"KIND, SRC = {kind!r}, {a.vm_parts or PARTS!r}\n" + EXTRACT, timeout_s=1800, show=True)
                got = json.loads(grab(rexec(a, FP_SRC + DATA, timeout_s=600), "DATA") or "{}").get(kind)
                if got != fps[kind]:
                    sys.exit(f"[data] {kind} after unpacking differs from the packed copy: {got} vs {fps[kind]}; stop and report")
                print(f"[data] {kind} unpacked and identical to the packed copy", flush=True)
            d = rexec(a, DINO, timeout_s=900, show=True)
            if not d or "DINO=ok" not in d:
                sys.exit("[setup] DINOv2 download failed")
            d = rexec(a, AIR, timeout_s=1800, show=True)
            if not d or "AIR=ok" not in d:
                sys.exit("[setup] Aircraft download failed or not 10000 images")
            left = int(a.max_hours * 60 - (time.time() - t0) / 60 - 10)
            rexec(a, f"PACK, RUNS, JOBS, DEADLINE, EST = {a.pack!r}, {','.join(todo)!r}, {a.jobs}, {left}, {a.est_factor}\n" + LAUNCH,
                  timeout_s=60, show=True)
        else:
            print("[run] runs already going on the VM: following them", flush=True)
        seen, last_tail, misses = set(), None, 0
        while True:
            time.sleep(90)
            st = grab(rexec(a, STATE, timeout_s=60, retries=2), "STATE")
            if st is None:
                misses += 1
                print(f"[poll] no answer from the VM ({misses}/8)", flush=True)
                if misses >= 8:
                    sys.exit("[poll] lost the VM; re-run the same command to resume (finished runs are kept in --out)")
                continue
            misses, st = 0, json.loads(st)
            if st["tail"] != last_tail:
                for line in st["tail"]:
                    print("   ", line, flush=True)
                last_tail = st["tail"]
            for n in st["finished"]:
                if n in names and n not in seen and not have(n):
                    print(f"[get] {n}: " + ("downloaded" if fetch(a, n, out) else "download incomplete, will retry"), flush=True)
                if have(n):
                    seen.add(n)
            hours = (time.time() - t0) / 3600
            if not st["alive"]:
                print(f"[run] runner ended: {st['done'] or 'no exit record'} after {hours:.2f} h", flush=True)
                break
            if hours > a.max_hours:
                print(f"[run] wall limit {a.max_hours} h reached: stopping the runs", flush=True)
                rexec(a, KILL, timeout_s=60, show=True)
                break
        st = json.loads(grab(rexec(a, STATE), "STATE") or '{"finished": []}')
        for n in st["finished"]:
            if n in names and not have(n):
                print(f"[get] {n}: " + ("downloaded" if fetch(a, n, out) else "download incomplete"), flush=True)
            elif n in names:
                colab(a, ["download", "-s", a.session, f"{OUT}/{n}/run.log", str(out / n / "run.log")], capture=True)  # the full log
        for n in names:
            if not have(n):
                if colab(a, ["download", "-s", a.session, f"{OUT}/{n}/run.log", str(out / n / "run.log")], capture=True).returncode == 0:
                    print(f"[get] {n}: not finished, run.log saved for the report", flush=True)
        missing = [n for n in names if not have(n)]
        print(f"[end] {len(names) - len(missing)}/{len(names)} runs in {out}; missing: {missing or 'none'}; {(time.time() - t0) / 3600:.2f} h", flush=True)
    finally:
        colab(a, ["usage"])
        if not a.keep:
            print(f"[vm] stopping {a.session}", flush=True)
            colab(a, ["stop", "-s", a.session])


def probe(a):
    """Get a VM (same tries as run) and leave it on, so that a later run with the same --session reuses it."""
    ensure_vm(a)
    out = rexec(a, "import subprocess\nprint('GPU=' + subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip())",
                timeout_s=120)
    print(f"[probe] OK session {a.session}: {grab(out, 'GPU')}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack-data")
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--part_mb", type=float, default=95)
    p.set_defaults(fn=pack_data)
    r = sub.add_parser("run")
    r.add_argument("--kernel", required=True, help="kernel(s) of kaggle_v8f.PLAN: 0 = smoke, 1-6 = real; 1,4 = both, one after the other on this VM")
    r.add_argument("--parts", required=True, help="the folder written by pack-data")
    r.add_argument("--out", default=str(HERE / "runs_r8" / "colab"))
    r.add_argument("--work", default=str(HERE / "worktree_v8"))
    r.add_argument("--session", default="v8f-a")
    r.add_argument("--config", default="", help="Colab CLI --config file, as in the earlier Colab packs")
    r.add_argument("--colab", default="colab", help="the Colab CLI executable")
    r.add_argument("--gpu", default="L4")
    r.add_argument("--fallback", default="A100,G4", help="comma list, tried in order when no --gpu is free")
    r.add_argument("--alloc_tries", type=int, default=3, help="rounds over all GPU kinds before giving up (exit 3)")
    r.add_argument("--alloc_wait_min", type=float, default=10.0, help="wait between rounds")
    r.add_argument("--est_factor", type=float, default=1.0, help="expected run time = Modal limit x this (L4 = Modal's GPU)")
    r.add_argument("--vm_parts", default="", help="a folder on the VM that already holds the parts (e.g. on the mounted Drive): no upload")
    r.add_argument("--drivemount", action="store_true", help="mount Google Drive on the VM first (for --vm_parts)")
    r.add_argument("--jobs", type=int, default=1, help="runs at the same time on the one GPU of the VM")
    r.add_argument("--max_hours", type=float, default=8.0)
    r.add_argument("--keep", action="store_true", help="leave the VM on at the end (smoke, then the real pack)")
    r.add_argument("--dry_run", action="store_true")
    r.set_defaults(fn=run)
    q = sub.add_parser("probe", help="ask for a VM and leave it on (to know whether Colab gives a second GPU)")
    q.add_argument("--session", required=True)
    q.add_argument("--config", default="")
    q.add_argument("--colab", default="colab")
    q.add_argument("--gpu", default="L4")
    q.add_argument("--fallback", default="", help="leave empty so that the second VM has the same GPU kind as the first")
    q.add_argument("--alloc_tries", type=int, default=2)
    q.add_argument("--alloc_wait_min", type=float, default=5.0)
    q.set_defaults(fn=probe)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
