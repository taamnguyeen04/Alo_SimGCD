"""Run a pack of modal_v8.py on any machine with a GPU (the Colab VM, the A6000 server, Kaggle) with exactly the commands used on Modal.
  python run_jobs.py --pack colab_all --store <STORE> --out <OUT> --jobs 4
  python run_jobs.py --pack kaggle_c100 --runs a,b --store <STORE> --out <OUT> --jobs 2 --gpus 0,1   (v8e: one run per GPU)
<STORE> is laid out like the Modal volume: data/cub/CUB_200_2011, data/cars, data/aircraft (if needed),
torch-cache/hub/facebookresearch_dinov2_main and torch-cache/hub/checkpoints/dinov2_vitb14_pretrain.pth.
A run whose summary.json exists in <OUT> is skipped, so the same command resumes after a disconnect.
The code that trains is worktree_v8 next to this file (made by 01_make_worktree.py); the modal package is not needed.
colab_v8.py starts this file on the Colab VM; you do not need to call it yourself there.
v8f: --deadline_min ends the whole batch in time (Kaggle deletes the outputs of a session that hits its 12 h limit): a run is not
started if it cannot end before the deadline (its Modal limit x --est_factor), and runs still going at the deadline are stopped.
"""
import argparse
import os
import subprocess
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent


class _NoModal(types.ModuleType):
    """Stands in for the modal package so that modal_v8.py can be imported for its packs and commands only."""

    def __getattr__(self, name):
        return self

    def __call__(self, *a, **k):
        return a[0] if len(a) == 1 and callable(a[0]) and not k else self


def load():
    sys.modules["modal"] = _NoModal("modal")
    sys.path.insert(0, str(HERE))
    import modal_v8
    return modal_v8


def pack_jobs(m, pack, runs="", only=""):
    jobs = [j if "arm" in j else dict(j, run_name=f"{j['run_name']}_ood", arm="ood") for j in m.PACKS[pack]]
    if runs:
        keep = set(runs.split(","))
        jobs = [j for j in jobs if j["run_name"] in keep]
    if only:
        jobs = [j for j in jobs if only in j["run_name"]]
    return jobs


def check_data(j, env):
    if j["dataset"] == "aircraft" and not os.path.isdir(env["SIMGCD_AIRCRAFT_ROOT"] + "/data/images"):
        sys.exit("Aircraft is missing: STORE/data/aircraft/fgvc-aircraft-2013b/data/images")
    if j["dataset"] == "cub" and not os.path.isfile(env["SIMGCD_CUB_ROOT"] + "/CUB_200_2011/images.txt"):
        sys.exit("CUB is missing: STORE/data/cub/CUB_200_2011/images.txt")
    if j["dataset"] == "scars" and not (os.path.isdir(env["SIMGCD_SCARS_ROOT"]) and os.listdir(env["SIMGCD_SCARS_ROOT"])):
        sys.exit("Stanford Cars is missing: STORE/data/cars")


def last_line(p):
    try:
        with open(p, "rb") as f:
            f.seek(max(0, os.path.getsize(p) - 4000))
            lines = [x for x in f.read().decode("utf-8", "replace").splitlines() if x.strip()]
        return lines[-1][:160] if lines else ""
    except OSError:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default=str(HERE / "worktree_v8"))
    ap.add_argument("--jobs", type=int, default=2, help="runs at the same time on this GPU")
    ap.add_argument("--runs", default="", help="comma list: run only these run names of the pack")
    ap.add_argument("--only", default="", help="run only the runs whose name contains this text, e.g. cub")
    ap.add_argument("--slow", type=float, default=0.0, help="a run is stopped after slow x its Modal time limit (default 1 + jobs)")
    ap.add_argument("--done_file", default="", help="written at the end with the exit code and the failed runs")
    ap.add_argument("--gpus", default="", help="v8e: comma list of GPU ids; each run gets the free GPU with the fewest runs (CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--num_workers", type=int, default=0, help="v8e: data-loader workers per run instead of the 4 of the Modal command (same for every run of a comparison)")
    ap.add_argument("--deadline_min", type=float, default=0.0, help="v8f: wall-clock budget of the whole batch in minutes (0 = none)")
    ap.add_argument("--est_factor", type=float, default=1.7, help="v8f: expected run time = Modal limit x this (T4 x2 on Kaggle about 1.7)")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    m = load()
    store, out, work = Path(a.store).resolve(), Path(a.out).resolve(), Path(a.work).resolve()
    m.OUT_ROOT, m.DATA, m.HUB = str(out), str(store / "data"), str(store / "torch-cache")
    jobs = pack_jobs(m, a.pack, a.runs, a.only)
    if a.dry_run:
        for j in jobs:
            print(j["run_name"], " ".join(m.command(j)[1:]))
        return
    slow = a.slow or 1.0 + a.jobs
    code, failed, skipped, t_batch = 1, [], [], time.time()
    try:
        assert (work / "sowf_a6000" / "train_bacon_v8.py").is_file(), f"no worktree at {work}: run 01_make_worktree.py first"
        try:
            env = m.data_env()
        except AssertionError:
            sys.exit("DINOv2 cache missing: STORE/torch-cache/hub/facebookresearch_dinov2_main/hubconf.py and hub/checkpoints/dinov2_vitb14_pretrain.pth")
        env["OMP_NUM_THREADS"] = env["MKL_NUM_THREADS"] = str(max(1, (os.cpu_count() or 4) // max(1, a.jobs)))
        for j in jobs:
            check_data(j, env)
        out.mkdir(parents=True, exist_ok=True)
        todo = [j for j in jobs if not (out / j["run_name"] / "summary.json").is_file()]
        gpus = [g for g in a.gpus.split(",") if g.strip()]
        print(f"{len(jobs) - len(todo)} done before, {len(todo)} to run, {a.jobs} at a time, cpus {os.cpu_count()}, gpus {gpus or 'all'}", flush=True)
        live, beat, on_gpu = [], time.time(), {}
        while todo or live:
            while todo and len(live) < a.jobs:
                j = todo.pop(0)
                if a.deadline_min > 0 and (time.time() - t_batch) / 60 + a.est_factor * j.get("minutes", 72) > a.deadline_min:
                    skipped.append(j["run_name"])
                    print(time.strftime("%H:%M"), "NOT STARTED (would pass the deadline)", j["run_name"], flush=True)
                    continue
                d = out / j["run_name"]
                d.mkdir(parents=True, exist_ok=True)
                c = m.command(j)
                c[0] = sys.executable
                if a.num_workers > 0:
                    c[c.index("--num_workers") + 1] = str(a.num_workers)
                e = dict(env)
                if gpus:
                    g = min(gpus, key=lambda x: sum(1 for q in live if on_gpu.get(q[0]["run_name"]) == x))
                    on_gpu[j["run_name"]] = g
                    e["CUDA_VISIBLE_DEVICES"] = g
                lf = open(d / "run.log", "w", encoding="utf-8")
                lf.write(m.env_line() + f"[RUNNER] run_jobs.py CUDA_VISIBLE_DEVICES={e.get('CUDA_VISIBLE_DEVICES', 'all')} num_workers={c[c.index('--num_workers') + 1]}\n")
                lf.flush()
                live.append((j, time.time(), lf, subprocess.Popen(c, cwd=str(work), env=e, stdout=lf, stderr=subprocess.STDOUT)))
                print(time.strftime("%H:%M"), "START", j["run_name"], f"gpu {e.get('CUDA_VISIBLE_DEVICES', 'all')}", flush=True)
            time.sleep(20)
            late = a.deadline_min > 0 and (time.time() - t_batch) / 60 > a.deadline_min
            for q in list(live):
                j, t0, lf, p = q
                mins = (time.time() - t0) / 60
                if p.poll() is None and mins > slow * j.get("minutes", 72):
                    p.kill()
                    p.wait()
                    lf.write(f"\n[STOPPED] time limit of {slow * j.get('minutes', 72):.0f} min reached\n")
                if p.poll() is None and late:
                    p.kill()
                    p.wait()
                    lf.write(f"\n[STOPPED] batch deadline of {a.deadline_min:.0f} min reached\n")
                if p.poll() is not None:
                    lf.close()
                    live.remove(q)
                    ok = p.returncode == 0 and (out / j["run_name"] / "summary.json").is_file()
                    if not ok:
                        failed.append(j["run_name"])
                    print(time.strftime("%H:%M"), "DONE" if ok else f"FAILED (code {p.returncode})", j["run_name"], f"{mins:.0f} min,",
                          f"{len(todo) + len(live)} left", flush=True)
            if live and time.time() - beat > 300:
                beat = time.time()
                for j, t0, _, _ in live:
                    print(time.strftime("%H:%M"), "RUNNING", j["run_name"], f"{(time.time() - t0) / 60:.0f} min |", last_line(out / j["run_name"] / "run.log"), flush=True)
        print("failed:", failed or "none", "| not started:", skipped or "none", flush=True)
        code = 1 if failed or skipped else 0
    finally:
        if a.done_file:
            Path(a.done_file).write_text(f"exit={code} failed={','.join(failed)} not_started={','.join(skipped)} minutes={(time.time() - t_batch) / 60:.0f}\n", encoding="utf-8")
    sys.exit(code)


if __name__ == "__main__":
    main()
