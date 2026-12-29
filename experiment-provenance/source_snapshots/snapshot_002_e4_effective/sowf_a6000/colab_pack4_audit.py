"""Colab Pack #4 — Surgical Scientific Audit (15 Runs, 5 Waves x 3 Parallel on L4, ~3.3h, ~9 CU).

Directly answers BOTH critical scientific verification questions with 100% controlled runs:
  Wave 0 (3 runs, Official Alo_SelEx V2, Aircraft s1, 50 ep, ~18 min):
    - Tests whether the +15.3 pp V1 SelEx Aircraft jump was inflated by the V1 bug,
      and measures the true Official Alo_SelEx V2 Plain vs NO-PLDA vs SW-GCD gain!
    - Also mirrors results into evidence/colab_pack3 so Pack #3 automatically skips them.

  Wave 1a (3 runs, BaCon v3 [EMA + param_hungarian + wd=1e-4], C100-IR50 s0, 100 ep, ~35 min):
    - Verifies BaCon v3 parity & tests Plain vs NO-PLDA vs SW-GCD on top of the strongest BaCon v3!

  Wave 1b (3 runs, Exact M1 [BaCon v3 + LP-FT] & V2+LP-FT, C100-IR50 s0, 100 ep, ~35 min):
    - Exact M1 (v3 + LP-FT warmup=5, bb_lr=0.2) Plain vs M1 + SW-GCD, plus V2+EMA+LP-FT control!

  Wave 2a (3 runs, Non-collapsing SimGCD + LP-FT, C100-IR50 s0, 200 ep, ~55 min):
    - Separates DINOv2 collapse-prevention from pure spectral SW-GCD & NO-PLDA gain on High-IR LT!

  Wave 2b (3 runs, Non-collapsing SimGCD + LP-FT, Aircraft s0, 200 ep, ~55 min):
    - Tests LP-FT + SW-GCD vs NO-PLDA on Fine-Grained Low-IR Aircraft!

Resilience guarantees:
  - Detached remote chunk launcher + short-lived 60s status polls (with retry) so a transient
    Colab WebSocket drop NEVER interrupts training or crashes the orchestrator!
  - Per-wave immediate download of summary.json, epoch_curve.csv, final_features.npz, logs & MMF CSV.
  - ALWAYS calls `colab stop` in `finally:` (unless --keep_alive).
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parents[1]
LOCAL_OUT = Path(r"D:\gcd-hosts\research_redesign\evidence\colab_pack4_audit")
PACK3_MIRROR = Path(r"D:\gcd-hosts\research_redesign\evidence\colab_pack3")
SCRATCH = Path(r"C:\Users\tam\.gemini\antigravity\brain\913e2f3d-e6e3-4cd2-8c80-416d114fa098\scratch")
DEFAULT_CFG = SCRATCH / "colab_sowf-colab-pack.json"

CODE_FILES = ["model.py", "backbone_adapter.py", "config.py"]
CODE_DIRS = ["data", "util", "sowf_a6000"]
SPLIT_DIRS = ("cifar100_k80_imb50", "aircraft_ssb_k50_imb10")

SIM = "sowf_a6000/train_simgcd_killtest.py"
BAC = "sowf_a6000/train_bacon_killtest.py"
SEL = "sowf_a6000/train_selex_killtest.py"

BACON_V3_FLAGS = [
    "--dist_power", "1.1", "--memax_weight", "1.0", "--cl_warmup", "1",
    "--known_sampling_power", "0.8", "--novel_sampling_power", "0.5",
    "--weight_decay", "1e-4", "--freq_mode", "parametric_hungarian", "--freq_ema", "0.5",
    "--use_ema_teacher", "--teacher_m0", "0.996",
]

BACON_M1_V3_FLAGS = BACON_V3_FLAGS + [
    "--bb_warmup_epochs", "5", "--bb_lr_scale", "0.2",
]

BACON_M1_V2_FLAGS = [
    "--dist_power", "1.1", "--memax_weight", "1.0", "--cl_warmup", "1",
    "--known_sampling_power", "0.8", "--novel_sampling_power", "0.5",
    "--weight_decay", "5e-5", "--freq_mode", "kmeans", "--freq_ema", "0.5",
    "--use_ema_teacher", "--teacher_m0", "0.996",
    "--bb_warmup_epochs", "5", "--bb_lr_scale", "0.2",
]

WAVES = [
    # Wave 1a: BaCon v3 (EMA + param_hungarian + wd=1e-4) on C100-IR50 s0
    (
        "audit_w1a_bacon_v3_c100_ir50",
        [
            (BAC, "audit_bacon_v3par_c100_ir50_s0_ema_plain", BACON_V3_FLAGS + [
                "--dataset", "cifar100", "--imb_ratio", "50", "--seed", "0", "--epochs", "100",
                "--batch_size", "128", "--num_workers", "2", "--srd_weight", "0.0",
                "--eval_epochs", "30,60,100",
            ]),
            (BAC, "audit_bacon_v3par_c100_ir50_s0_ema_swgcd", BACON_V3_FLAGS + [
                "--dataset", "cifar100", "--imb_ratio", "50", "--seed", "0", "--epochs", "100",
                "--batch_size", "128", "--num_workers", "2", "--srd_weight", "2.0",
                "--sowf_mode", "dual_pow", "--sowf_refresh", "0", "--anchor_alpha", "1.00",
                "--adaptive_srd", "--eval_epochs", "30,60,100",
            ]),
            (BAC, "audit_bacon_v3par_c100_ir50_s0_ema_noplda", BACON_V3_FLAGS + [
                "--dataset", "cifar100", "--imb_ratio", "50", "--seed", "0", "--epochs", "100",
                "--batch_size", "128", "--num_workers", "2", "--srd_weight", "2.0",
                "--sowf_mode", "raw", "--sowf_refresh", "0", "--anchor_alpha", "1.00",
                "--adaptive_srd", "--auto_match_tau", "--eval_epochs", "30,60,100",
            ]),
        ],
    ),
    # Wave 0 (~35 min on L4 with max_par=2): Official Alo_SelEx V2 Aircraft s1 — checks the +15.3 pp jump!
    (
        "audit_w0_selex_v2_official_air_s1",
        [
            (SEL, "selex_v2_air_s1_50ep_plain", [
                "--dataset", "aircraft", "--imb_ratio", "10", "--seed", "1", "--official_selex",
                "--batch_size", "128", "--num_workers", "2", "--srd_weight", "0.0",
                "--eval_epochs", "25,50",
            ]),
            (SEL, "selex_v2_air_s1_50ep_swgcd_a0", [
                "--dataset", "aircraft", "--imb_ratio", "10", "--seed", "1", "--official_selex",
                "--batch_size", "128", "--num_workers", "2", "--srd_weight", "2.0",
                "--sowf_mode", "dual_pow", "--sowf_refresh", "10", "--anchor_alpha", "0.0",
                "--eval_epochs", "25,50",
            ]),
            (SEL, "selex_v2_air_s1_50ep_noplda_a0", [
                "--dataset", "aircraft", "--imb_ratio", "10", "--seed", "1", "--official_selex",
                "--batch_size", "128", "--num_workers", "2", "--srd_weight", "2.0",
                "--sowf_mode", "raw", "--sowf_refresh", "10", "--anchor_alpha", "0.0",
                "--auto_match_tau", "--eval_epochs", "25,50",
            ]),
        ],
    ),
    # Wave 2b (~1.5h on L4): Non-collapsing SimGCD + LP-FT on Fine-Grained Aircraft s0
    (
        "audit_w2b_simgcd_lpft_air",
        [
            (SIM, "audit_simgcd_lpft_air_s0_plain", [
                "--dataset", "aircraft", "--imb_ratio", "10", "--seed", "0", "--epochs", "200",
                "--batch_size", "128", "--num_workers", "2",
                "--bb_warmup_epochs", "5", "--bb_lr_scale", "0.2",
                "--srd_weight", "0.0", "--eval_epochs", "30,60,100,200",
            ]),
            (SIM, "audit_simgcd_lpft_air_s0_swgcd", [
                "--dataset", "aircraft", "--imb_ratio", "10", "--seed", "0", "--epochs", "200",
                "--batch_size", "128", "--num_workers", "2",
                "--bb_warmup_epochs", "5", "--bb_lr_scale", "0.2",
                "--srd_weight", "2.0", "--sowf_mode", "dual_pow", "--sowf_refresh", "10",
                "--anchor_alpha", "0.35", "--eval_epochs", "30,60,100,200",
            ]),
            (SIM, "audit_simgcd_lpft_air_s0_noplda", [
                "--dataset", "aircraft", "--imb_ratio", "10", "--seed", "0", "--epochs", "200",
                "--batch_size", "128", "--num_workers", "2",
                "--bb_warmup_epochs", "5", "--bb_lr_scale", "0.2",
                "--srd_weight", "2.0", "--sowf_mode", "raw", "--sowf_refresh", "10",
                "--anchor_alpha", "0.35", "--auto_match_tau", "--eval_epochs", "30,60,100,200",
            ]),
        ],
    ),
    # Wave 1b: Exact M1 (BaCon v3 + LP-FT) Plain vs SW-GCD + V2+EMA+LP-FT control on C100-IR50 s0
    (
        "audit_w1b_bacon_m1_lpft_c100_ir50",
        [
            (BAC, "audit_bacon_m1_lpft_c100_ir50_s0_plain", BACON_M1_V3_FLAGS + [
                "--dataset", "cifar100", "--imb_ratio", "50", "--seed", "0", "--epochs", "100",
                "--batch_size", "128", "--num_workers", "2", "--srd_weight", "0.0",
                "--eval_epochs", "30,60,100",
            ]),
            (BAC, "audit_bacon_m1_lpft_c100_ir50_s0_swgcd", BACON_M1_V3_FLAGS + [
                "--dataset", "cifar100", "--imb_ratio", "50", "--seed", "0", "--epochs", "100",
                "--batch_size", "128", "--num_workers", "2", "--srd_weight", "2.0",
                "--sowf_mode", "dual_pow", "--sowf_refresh", "0", "--anchor_alpha", "1.00",
                "--adaptive_srd", "--eval_epochs", "30,60,100",
            ]),
            (BAC, "audit_bacon_v2_lpft_c100_ir50_s0_plain", BACON_M1_V2_FLAGS + [
                "--dataset", "cifar100", "--imb_ratio", "50", "--seed", "0", "--epochs", "100",
                "--batch_size", "128", "--num_workers", "2", "--srd_weight", "0.0",
                "--eval_epochs", "30,60,100",
            ]),
        ],
    ),
    # Wave 2a: Non-collapsing SimGCD + LP-FT on High-IR C100-IR50 s0
    (
        "audit_w2a_simgcd_lpft_c100_ir50",
        [
            (SIM, "audit_simgcd_lpft_c100_ir50_s0_plain", [
                "--dataset", "cifar100", "--imb_ratio", "50", "--seed", "0", "--epochs", "200",
                "--batch_size", "128", "--num_workers", "2",
                "--bb_warmup_epochs", "5", "--bb_lr_scale", "0.2",
                "--srd_weight", "0.0", "--eval_epochs", "30,60,100,200",
            ]),
            (SIM, "audit_simgcd_lpft_c100_ir50_s0_swgcd", [
                "--dataset", "cifar100", "--imb_ratio", "50", "--seed", "0", "--epochs", "200",
                "--batch_size", "128", "--num_workers", "2",
                "--bb_warmup_epochs", "5", "--bb_lr_scale", "0.2",
                "--srd_weight", "2.0", "--sowf_mode", "dual_pow", "--sowf_refresh", "0",
                "--anchor_alpha", "1.00", "--adaptive_srd", "--eval_epochs", "30,60,100,200",
            ]),
            (SIM, "audit_simgcd_lpft_c100_ir50_s0_noplda", [
                "--dataset", "cifar100", "--imb_ratio", "50", "--seed", "0", "--epochs", "200",
                "--batch_size", "128", "--num_workers", "2",
                "--bb_warmup_epochs", "5", "--bb_lr_scale", "0.2",
                "--srd_weight", "2.0", "--sowf_mode", "raw", "--sowf_refresh", "0",
                "--anchor_alpha", "1.00", "--adaptive_srd", "--auto_match_tau",
                "--eval_epochs", "30,60,100,200",
            ]),
        ],
    ),
]


def build_zip(zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        def add(p: Path, arc: str) -> None:
            nonlocal n
            data = p.read_bytes()
            if p.suffix == ".py":
                compile(data, str(p), "exec")
            z.writestr(arc, data)
            n += 1

        for f in CODE_FILES:
            p = REPO / f
            if p.is_file():
                add(p, f)
        for d in CODE_DIRS:
            for root, dirs, files in os.walk(REPO / d):
                dirs[:] = [x for x in dirs if x != "__pycache__"]
                for f in sorted(files):
                    if f.endswith((".pyc", ".sh")) or f.startswith(("modal_", "kaggle_push", "colab_")):
                        continue
                    p = Path(root) / f
                    add(p, p.relative_to(REPO).as_posix())
        for split_dir in SPLIT_DIRS:
            sp = REPO / "data_uq_idxs_bacon" / split_dir
            if not sp.is_dir():
                raise FileNotFoundError(f"Missing required split dir: {sp}")
            for p in sorted(sp.iterdir()):
                if p.is_file():
                    add(p, p.relative_to(REPO).as_posix())
    print(f"[bundle] packed {n} files -> {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)", flush=True)


def run_colab(
    cfg: Path,
    args: list[str],
    check: bool = True,
    capture: bool = False,
    quiet: bool = False,
    proc_timeout: int | None = 180,
) -> subprocess.CompletedProcess:
    cmd = ["colab", "--config", str(cfg)] + args
    if not quiet:
        print(f"[colab] $ {' '.join(cmd)}", flush=True)
    try:
        return subprocess.run(cmd, check=check, capture_output=capture, text=capture, timeout=proc_timeout)
    except subprocess.TimeoutExpired:
        if not quiet:
            print(f"[WARN] colab subprocess timed out after {proc_timeout}s: {' '.join(args[:3])}", flush=True)
        return subprocess.CompletedProcess(cmd, returncode=124, stdout="", stderr="TimeoutExpired")


def exec_remote(
    cfg: Path,
    session: str,
    py_code: str,
    check: bool = True,
    retries: int = 3,
    capture: bool = False,
    quiet: bool = False,
    timeout_s: int = 180,
) -> subprocess.CompletedProcess:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(py_code)
        tmp_path = tf.name
    try:
        last_res: subprocess.CompletedProcess | None = None
        for attempt in range(1, retries + 1):
            res = run_colab(
                cfg,
                ["exec", "-s", session, "--timeout", str(timeout_s), "-f", tmp_path],
                check=False,
                capture=capture,
                quiet=quiet,
                proc_timeout=timeout_s + 45,
            )
            last_res = res
            if res.returncode == 0:
                return res
            print(f"[WARN] colab exec failed (attempt {attempt}/{retries}, rc={res.returncode}), retrying in 8s...", flush=True)
            time.sleep(8)
        if check and last_res is not None:
            raise subprocess.CalledProcessError(last_res.returncode, "colab exec")
        return last_res  # type: ignore[return-value]
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def provision_best_gpu(cfg: Path, session: str, gpu_pref: str) -> str:
    if gpu_pref == "AUTO":
        candidates = [("A100", False), ("L4", False), ("T4", True)]
    else:
        candidates = [(gpu_pref, gpu_pref == "T4")]
    for g, hm in candidates:
        args = ["new", "-s", session, "--gpu", g]
        if hm:
            args.append("--high-mem")
        print(f"[PROVISION] Trying Colab GPU={g} (high_mem={hm})...", flush=True)
        res = run_colab(cfg, args, check=False)
        if res.returncode == 0:
            print(f"[PROVISION] SUCCESS -> acquired {g}!", flush=True)
            return g
        print(f"[PROVISION] {g} unavailable (rc={res.returncode}), trying next...", flush=True)
    raise RuntimeError(f"Could not provision any Colab GPU from {candidates}")


def run_detached_wave(cfg: Path, session: str, cname: str, chunk_jobs: list[tuple[str, str, list[str]]]) -> None:
    """Writes a self-contained runner script to Colab, launches it detached via start_new_session=True,
    and polls every 60s via short 15s `colab exec` calls so WebSocket drops NEVER abort training."""
    runner_script = f'''#!/usr/bin/env python3
import os, subprocess, sys, time, traceback, torch

os.chdir("/content/sowf_work")
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
env["SIMGCD_CIFAR100_ROOT"] = "/content/data/cifar100"
env["SIMGCD_AIRCRAFT_ROOT"] = "/content/data/fgvc-aircraft-2013b"
env["OMP_NUM_THREADS"] = "2"
env["MKL_NUM_THREADS"] = "2"

cname = {cname!r}
jobs = {chunk_jobs!r}
done_flag = f"/content/logs/{{cname}}.done"
status_file = f"/content/logs/{{cname}}.status"

def write_status(txt: str) -> None:
    with open(status_file, "w", encoding="utf-8") as sf:
        sf.write(txt)

try:
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
    has_official_selex = any("--official_selex" in fl for _, _, fl in jobs)
    if has_official_selex:
        # Official SelEx unfreezes blocks 9-11 + 65536-d head (~7.5 GB/worker) -> cap at 2 on L4 (22 GB)
        max_par = 4 if vram_gb >= 35.0 else (2 if vram_gb >= 18.0 else 1)
    else:
        max_par = 4 if vram_gb >= 35.0 else (3 if vram_gb >= 21.0 else (2 if vram_gb >= 14.0 else 1))
    print(f"[{{cname}}] VRAM={{vram_gb:.1f}}GB official_selex={{has_official_selex}} -> max_parallel={{max_par}} for {{len(jobs)}} jobs", flush=True)

    for chunk_i in range(0, len(jobs), max_par):
        chunk = jobs[chunk_i:chunk_i + max_par]
        procs = []
        for trainer, rname, flags in chunk:
            log_p = f"/content/logs/{{rname}}.log"
            lf = open(log_p, "w", encoding="utf-8")
            cmd = [sys.executable, "-u", trainer, "--run_name", rname, "--out_root", "/content/sowf_out"] + flags
            print(f"  [SPAWN] {{rname}} -> {{log_p}}", flush=True)
            p = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
            procs.append((rname, p, lf, log_p))

        t0 = time.time()
        while True:
            elapsed = (time.time() - t0) / 60.0
            parts = []
            for rn, p, lf, lp in procs:
                st = "RUN" if p.poll() is None else f"RC={{p.returncode}}"
                try:
                    lines = [l.strip() for l in open(lp, encoding="utf-8", errors="replace").read().splitlines() if l.strip()]
                    last = next((l for l in reversed(lines) if ("ep " in l or "MILESTONE" in l or "DONE" in l or "Error" in l)), lines[-1] if lines else "")
                except Exception:
                    last = ""
                parts.append(f"{{rn}}[{{st}}]: {{last[:72]}}")
            line = f"[t={{elapsed:5.1f}}m] " + " | ".join(parts)
            write_status(line)
            print("  " + line, flush=True)
            if all(p.poll() is not None for _, p, _, _ in procs):
                break
            time.sleep(45)

        for rn, p, lf, lp in procs:
            lf.close()
            print(f"  [FINISHED] {{rn}} rc={{p.returncode}}", flush=True)
            try:
                for l in open(lp, encoding="utf-8", errors="replace").read().splitlines():
                    if any(k in l for k in ("[MILESTONE", "[DONE]", "Traceback", "Error")):
                        print(f"    {{rn}} | {{l}}", flush=True)
            except Exception:
                pass

    write_status("[MMF] Evaluating full MMF metrics...")
    p_mmf = subprocess.Popen(
        [sys.executable, "-u", "sowf_a6000/eval_full_mmf.py", "--out_root", "/content/sowf_out", "--include_du"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    job_names = {{rn for _, rn, _ in jobs}}
    for l in p_mmf.stdout:
        if any(k in l for k in ("Run Name", "----")) or any(rn in l for rn in job_names):
            print(l, end="", flush=True)
    p_mmf.wait()
    with open(done_flag, "w", encoding="utf-8") as df:
        df.write("OK\\n")
except Exception:
    traceback.print_exc()
    with open(done_flag, "w", encoding="utf-8") as df:
        df.write("ERROR\\n")
'''
    launch_py = f'''
import os, subprocess, sys
os.makedirs("/content/logs", exist_ok=True)
runner_path = "/content/logs/{cname}_runner.py"
runner_log = "/content/logs/{cname}_runner.log"
done_flag = "/content/logs/{cname}.done"
pid_file = "/content/logs/{cname}.pid"

already_running = False
if os.path.isfile(pid_file) and not os.path.isfile(done_flag):
    try:
        old_pid = int(open(pid_file).read().strip())
        os.kill(old_pid, 0)
        already_running = True
        print(f"[ATTACH EXISTING] {cname} pid={{old_pid}} is already running!", flush=True)
    except Exception:
        already_running = False

if not already_running:
    # Also detect orphan runner process by cmdline in case pid_file was not written
    out_ps = subprocess.check_output(["ps", "-ef"]).decode(errors="replace")
    if "{cname}_runner.py" in out_ps and not os.path.isfile(done_flag):
        already_running = True
        print(f"[ATTACH EXISTING] {cname} runner detected via ps!", flush=True)

if not already_running:
    if os.path.isfile(done_flag):
        os.remove(done_flag)
    with open(runner_path, "w", encoding="utf-8") as f:
        f.write({runner_script!r})
    lf = open(runner_log, "w", encoding="utf-8")
    p = subprocess.Popen(
        [sys.executable, "-u", runner_path],
        stdin=subprocess.DEVNULL,
        stdout=lf,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    with open(pid_file, "w", encoding="utf-8") as pf:
        pf.write(str(p.pid))
    print(f"[DETACHED LAUNCH] {cname} pid={{p.pid}}", flush=True)
'''
    exec_remote(cfg, session, launch_py, retries=3, timeout_s=60)

    poll_py = f'''
import os
done_flag = "/content/logs/{cname}.done"
status_file = "/content/logs/{cname}.status"
if os.path.isfile(done_flag):
    print("STATE=DONE " + open(done_flag).read().strip())
    log_p = "/content/logs/{cname}_runner.log"
    if os.path.isfile(log_p):
        lines = open(log_p, encoding="utf-8", errors="replace").read().splitlines()
        for l in lines[-45:]:
            print("  " + l)
else:
    st = open(status_file, encoding="utf-8", errors="replace").read().strip() if os.path.isfile(status_file) else "starting..."
    print("STATE=RUNNING " + st)
'''
    consecutive_err = 0
    while True:
        time.sleep(90)
        res = exec_remote(cfg, session, poll_py, check=False, retries=2, capture=True, quiet=True, timeout_s=45)
        if res.returncode != 0:
            consecutive_err += 1
            print(f"  [POLL WARN] {cname} poll failed ({consecutive_err}/8), continuing...", flush=True)
            if consecutive_err >= 8:
                raise RuntimeError(f"Lost Colab session '{session}' for 8 consecutive polls during {cname}")
            continue
        consecutive_err = 0
        out = (res.stdout or "").strip()
        for line in out.splitlines():
            if line.startswith("STATE="):
                print(f"  [{cname}] {line}", flush=True)
            elif "STATE=DONE" in out:
                print(line, flush=True)
        if "STATE=DONE" in out:
            break


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=str, default="AUTO", choices=["AUTO", "A100", "L4", "T4"])
    ap.add_argument("--session", type=str, default="sowf-pack3")
    ap.add_argument("--config_path", type=str, default=str(DEFAULT_CFG))
    ap.add_argument("--max_wall_hours", type=float, default=6.5)
    ap.add_argument("--reuse_session", action="store_true", default=False)
    ap.add_argument("--skip_setup", action="store_true", default=False)
    ap.add_argument("--keep_alive", action="store_true", default=False)
    ap.add_argument("--dry_run", action="store_true", default=False)
    a = ap.parse_args()

    LOCAL_OUT.mkdir(parents=True, exist_ok=True)
    PACK3_MIRROR.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    cfg = Path(a.config_path)
    zip_path = SCRATCH / f"{a.session}_audit_bundle.zip"
    build_zip(zip_path)

    total_runs = sum(len(jobs) for _, jobs in WAVES)
    if a.dry_run:
        print(f"[DRY RUN] {len(WAVES)} waves, {total_runs} runs (gpu={a.gpu}, cfg={cfg}):")
        for wname, jobs in WAVES:
            print(f"  {wname}: {[r for _, r, _ in jobs]}")
        return

    t_all = time.time()
    provisioned = False
    try:
        if a.reuse_session:
            gpu_got = "L4" if a.gpu == "AUTO" else a.gpu
            provisioned = True
            print(f"[REUSE] Reusing existing Colab session '{a.session}' (gpu={gpu_got})", flush=True)
        else:
            gpu_got = provision_best_gpu(cfg, a.session, a.gpu)
            provisioned = True
        run_colab(cfg, ["usage"], check=False)
        if not a.skip_setup:
            need_aircraft = any(
                "aircraft" in fl
                for _, jobs in WAVES
                for _, rn, fl in jobs
                if not (LOCAL_OUT / rn / "summary.json").is_file()
            )
            run_colab(cfg, ["upload", "-s", a.session, str(zip_path), "/content/sowf_bundle.zip"])

            setup_py = f'''
import os, sys, tarfile, zipfile, torch, torchvision
os.makedirs("/content/sowf_work", exist_ok=True)
with zipfile.ZipFile("/content/sowf_bundle.zip") as z:
    z.extractall("/content/sowf_work")
os.makedirs("/content/data/cifar100", exist_ok=True)
os.makedirs("/content/sowf_out", exist_ok=True)
os.makedirs("/content/logs", exist_ok=True)
dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
print(f"[SETUP] GPU={{dev}} ({{vram_gb:.1f}} GB VRAM) | CPUs={{os.cpu_count()}}", flush=True)

if not os.path.isdir("/content/data/cifar100/cifar-100-python"):
    print("[SETUP] Downloading CIFAR-100...", flush=True)
    torchvision.datasets.CIFAR100(root="/content/data/cifar100", train=True, download=True)
    torchvision.datasets.CIFAR100(root="/content/data/cifar100", train=False, download=True)

if {need_aircraft!r}:
    air_txt = "/content/data/fgvc-aircraft-2013b/data/images_variant_trainval.txt"
    air_tgz = "/content/data/fgvc-aircraft-2013b.tar.gz"
    if not os.path.isfile(air_txt):
        if os.path.isfile(air_tgz) and os.path.getsize(air_tgz) > 2_500_000_000:
            print(f"[SETUP] Extracting cached {{air_tgz}} ({{os.path.getsize(air_tgz)/1e9:.2f}} GB)...", flush=True)
            try:
                with tarfile.open(air_tgz, "r:gz") as tf:
                    tf.extractall("/content/data")
            except Exception as e:
                print(f"[SETUP] Cached tar extract failed ({{e}}), re-downloading...", flush=True)
                os.remove(air_tgz)
        if not os.path.isfile(air_txt):
            print("[SETUP] Downloading FGVC-Aircraft...", flush=True)
            torchvision.datasets.FGVCAircraft(root="/content/data", split="trainval", download=True)
else:
    print("[SETUP] Skipping FGVC-Aircraft download (not needed by pending waves).", flush=True)

sys.path.insert(0, "/content/sowf_work")
os.chdir("/content/sowf_work")
from backbone_adapter import load_backbone
_ = load_backbone("dinov2_vitb14", pretrained=True)
print("[SETUP] Datasets + DINOv2 ready!", flush=True)
'''
            exec_remote(cfg, a.session, setup_py, retries=3, timeout_s=600)
        else:
            print("[SKIP SETUP] Re-attaching directly to warm configured Colab VM.", flush=True)

        for wname, jobs in WAVES:
            pending = [(tr, rn, fl) for tr, rn, fl in jobs if not (LOCAL_OUT / rn / "summary.json").is_file()]
            if not pending:
                print(f"[SKIP WAVE] {wname} already downloaded locally.", flush=True)
                continue
            elapsed_hrs = (time.time() - t_all) / 3600.0
            if elapsed_hrs >= a.max_wall_hours:
                print(f"[TIME CAP] Reached {elapsed_hrs:.2f}h >= {a.max_wall_hours}h cap.", flush=True)
                return
            t_w = time.time()
            print(f"\n================ LAUNCHING {wname} ({len(pending)} parallel on {gpu_got}) ================", flush=True)
            run_detached_wave(cfg, a.session, wname, pending)

            for _, rname, _ in pending:
                ldir = LOCAL_OUT / rname
                ldir.mkdir(parents=True, exist_ok=True)
                for fn in ("summary.json", "epoch_curve.csv", "final_features.npz"):
                    run_colab(cfg, ["download", "-s", a.session, f"/content/sowf_out/{rname}/{fn}", str(ldir / fn)], check=False)
                run_colab(cfg, ["download", "-s", a.session, f"/content/logs/{rname}.log", str(ldir / f"{rname}.log")], check=False)
                if rname.startswith("selex_v2_"):
                    mdir = PACK3_MIRROR / rname
                    mdir.mkdir(parents=True, exist_ok=True)
                    for p in ldir.iterdir():
                        if p.is_file():
                            shutil.copy2(p, mdir / p.name)
            run_colab(cfg, ["download", "-s", a.session, "/content/sowf_out/full_mmf_table.csv", str(LOCAL_OUT / f"mmf_{wname}.csv")], check=False)
            run_colab(cfg, ["usage"], check=False)
            print(f"[WAVE SAVED] {wname} in {(time.time() - t_w) / 60.0:.1f} min -> {LOCAL_OUT}", flush=True)

        print(f"\n[COLAB PACK 4 AUDIT DONE] total wall time = {(time.time() - t_all) / 60.0:.1f} min", flush=True)
    finally:
        if provisioned and not a.keep_alive:
            print(f"[CLEANUP] Stopping Colab VM '{a.session}' to protect Compute Units...", flush=True)
            run_colab(cfg, ["stop", "-s", a.session], check=False)
            run_colab(cfg, ["usage"], check=False)


if __name__ == "__main__":
    main()
