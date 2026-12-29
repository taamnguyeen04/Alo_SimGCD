"""Colab Pack #2 — Zero-Overlap IJCAI Killer Batch (15 Runs: BIA ICLR 2026 Head-to-Head + SelEx C100-IR100 + Aircraft 3-Seed 9/9!).

Auto-selects the fastest available Colab GPU (A100 -> L4 -> T4 --high-mem), packs 4/3/2 parallel
ViT-B/14 FP16 jobs, downloads every chunk immediately upon completion (zero loss), respects a
configurable wall-clock cap before Colab's 12h timeout, and ALWAYS calls `colab stop` in `finally`.

ZERO overlap with A6000 Wave 3, Kaggle Waves 1-8, or Colab Pair 1:
  Wave 1 (4 runs) — Direct Plug-and-Play Head-to-Head vs BIA (ICLR 2026) on CIFAR-100-LT:
      c100_ir50_s0_200ep_bia004, c100_ir50_s0_200ep_bia010,
      c100_ir100_s0_200ep_bia004, c100_ir50_s0_200ep_swgcd_plus_bia
  Wave 2 (4 runs) — Host #3 Alo_SelEx on CIFAR-100-LT IR=100 (brings SelEx to 6/6 benchmarks!) + BaCon+BIA:
      selex_c100_ir100_s0_100ep_{plain, swgcd_t0d, noplda_t0}, bacon_c100_ir50_s0_100ep_bia004
  Wave 3 (4 runs) — Closes 4th Complete 3-Seed 9/9 Table (Aircraft-100) + Fine-Grained BIA + BaCon Aircraft s2:
      air_s2_200ep_plain, air_s0_200ep_bia004, bacon_air_s2_100ep_plain, bacon_air_s2_100ep_swgcd_a0
  Wave 4 (3 runs) — Closes BaCon Aircraft 3-Seed 9/9 + Remaining BaCon+BIA Head-to-Head:
      bacon_air_s2_100ep_noplda_a0, bacon_c100_ir100_s0_100ep_bia004, bacon_air_s0_100ep_bia004
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parents[1]
LOCAL_OUT = Path(r"D:\gcd-hosts\research_redesign\evidence\colab_pack2")
SCRATCH = Path(r"C:\Users\tam\.gemini\antigravity\brain\913e2f3d-e6e3-4cd2-8c80-416d114fa098\scratch")
DEFAULT_CFG = SCRATCH / "colab_sowf-colab-pack.json"

CODE_FILES = ["model.py", "backbone_adapter.py", "config.py"]
CODE_DIRS = ["data", "util", "sowf_a6000"]
SPLIT_DIRS = ("cifar100_k80_imb50", "cifar100_k80_imb100", "aircraft_ssb_k50_imb10")

SIM = "sowf_a6000/train_simgcd_killtest.py"
BAC = "sowf_a6000/train_bacon_killtest.py"
SEL = "sowf_a6000/train_selex_killtest.py"

WAVES = [
    # Wave 1: Direct Plug-and-Play Head-to-Head vs BIA (ICLR 2026) on CIFAR-100-LT
    (
        "pack2_w1_bia_c100",
        [
            (SIM, "c100_ir50_s0_200ep_bia004", [
                "--dataset", "cifar100", "--imb_ratio", "50", "--seed", "0", "--epochs", "200",
                "--batch_size", "128", "--num_workers", "2", "--srd_weight", "0.0",
                "--bia_lambda", "0.004", "--eval_epochs", "30,60,100,200",
            ]),
            (SIM, "c100_ir50_s0_200ep_bia010", [
                "--dataset", "cifar100", "--imb_ratio", "50", "--seed", "0", "--epochs", "200",
                "--batch_size", "128", "--num_workers", "2", "--srd_weight", "0.0",
                "--bia_lambda", "0.010", "--eval_epochs", "30,60,100,200",
            ]),
            (SIM, "c100_ir100_s0_200ep_bia004", [
                "--dataset", "cifar100", "--imb_ratio", "100", "--seed", "0", "--epochs", "200",
                "--batch_size", "128", "--num_workers", "2", "--srd_weight", "0.0",
                "--bia_lambda", "0.004", "--eval_epochs", "30,60,100,200",
            ]),
            (SIM, "c100_ir50_s0_200ep_swgcd_plus_bia", [
                "--dataset", "cifar100", "--imb_ratio", "50", "--seed", "0", "--epochs", "200",
                "--batch_size", "128", "--num_workers", "2", "--srd_weight", "2.0",
                "--sowf_mode", "dual_pow", "--sowf_refresh", "0", "--anchor_alpha", "1.00",
                "--adaptive_srd", "--bia_lambda", "0.004", "--eval_epochs", "30,60,100,200",
            ]),
        ],
    ),
    # Wave 2: Alo_SelEx on CIFAR-100-LT IR=100 (6th benchmark on Host #3!) + BaCon + BIA IR=50
    (
        "pack2_w2_selex_ir100_bacon_bia",
        [
            (SEL, "selex_c100_ir100_s0_100ep_plain", [
                "--dataset", "cifar100", "--imb_ratio", "100", "--seed", "0", "--epochs", "100",
                "--batch_size", "128", "--num_workers", "2", "--srd_weight", "0.0",
                "--eval_epochs", "30,60,100",
            ]),
            (SEL, "selex_c100_ir100_s0_100ep_swgcd_t0d", [
                "--dataset", "cifar100", "--imb_ratio", "100", "--seed", "0", "--epochs", "100",
                "--batch_size", "128", "--num_workers", "2", "--srd_weight", "2.0",
                "--sowf_mode", "dual_pow", "--sowf_refresh", "0", "--anchor_alpha", "1.00",
                "--adaptive_srd", "--eval_epochs", "30,60,100",
            ]),
            (SEL, "selex_c100_ir100_s0_100ep_noplda_t0", [
                "--dataset", "cifar100", "--imb_ratio", "100", "--seed", "0", "--epochs", "100",
                "--batch_size", "128", "--num_workers", "2", "--srd_weight", "2.0",
                "--sowf_mode", "raw", "--sowf_refresh", "0", "--anchor_alpha", "1.00",
                "--adaptive_srd", "--auto_match_tau", "--eval_epochs", "30,60,100",
            ]),
            (BAC, "bacon_c100_ir50_s0_100ep_bia004", [
                "--dataset", "cifar100", "--imb_ratio", "50", "--seed", "0", "--epochs", "100",
                "--batch_size", "128", "--num_workers", "2", "--srd_weight", "0.0",
                "--bia_lambda", "0.004", "--eval_epochs", "30,60,100",
            ]),
        ],
    ),
    # Wave 3: Closes Aircraft 3-Seed 9/9 + SimGCD Aircraft BIA + BaCon Aircraft s2 (Plain & SW-GCD)
    (
        "pack2_w3_aircraft_9of9_and_bia",
        [
            (SIM, "air_s2_200ep_plain", [
                "--dataset", "aircraft", "--imb_ratio", "10", "--seed", "2", "--epochs", "200",
                "--batch_size", "128", "--num_workers", "2", "--srd_weight", "0.0",
                "--eval_epochs", "30,60,100,200",
            ]),
            (SIM, "air_s0_200ep_bia004", [
                "--dataset", "aircraft", "--imb_ratio", "10", "--seed", "0", "--epochs", "200",
                "--batch_size", "128", "--num_workers", "2", "--srd_weight", "0.0",
                "--bia_lambda", "0.004", "--eval_epochs", "30,60,100,200",
            ]),
            (BAC, "bacon_air_s2_100ep_plain", [
                "--dataset", "aircraft", "--imb_ratio", "10", "--seed", "2", "--epochs", "100",
                "--batch_size", "128", "--num_workers", "2", "--srd_weight", "0.0",
                "--eval_epochs", "30,60,100",
            ]),
            (BAC, "bacon_air_s2_100ep_swgcd_a0", [
                "--dataset", "aircraft", "--imb_ratio", "10", "--seed", "2", "--epochs", "100",
                "--batch_size", "128", "--num_workers", "2", "--srd_weight", "2.0",
                "--sowf_mode", "dual_pow", "--sowf_refresh", "10", "--anchor_alpha", "0.00",
                "--adaptive_srd", "--eval_epochs", "30,60,100",
            ]),
        ],
    ),
    # Wave 4: Closes BaCon Aircraft 3-Seed 9/9 + BaCon BIA on IR=100 & Aircraft
    (
        "pack2_w4_bacon_air_s2_and_bia",
        [
            (BAC, "bacon_air_s2_100ep_noplda_a0", [
                "--dataset", "aircraft", "--imb_ratio", "10", "--seed", "2", "--epochs", "100",
                "--batch_size", "128", "--num_workers", "2", "--srd_weight", "2.0",
                "--sowf_mode", "raw", "--sowf_refresh", "10", "--anchor_alpha", "0.00",
                "--adaptive_srd", "--auto_match_tau", "--eval_epochs", "30,60,100",
            ]),
            (BAC, "bacon_c100_ir100_s0_100ep_bia004", [
                "--dataset", "cifar100", "--imb_ratio", "100", "--seed", "0", "--epochs", "100",
                "--batch_size", "128", "--num_workers", "2", "--srd_weight", "0.0",
                "--bia_lambda", "0.004", "--eval_epochs", "30,60,100",
            ]),
            (BAC, "bacon_air_s0_100ep_bia004", [
                "--dataset", "aircraft", "--imb_ratio", "10", "--seed", "0", "--epochs", "100",
                "--batch_size", "128", "--num_workers", "2", "--srd_weight", "0.0",
                "--bia_lambda", "0.004", "--eval_epochs", "30,60,100",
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


def run_colab(cfg: Path, args: list[str], check: bool = True) -> subprocess.CompletedProcess:
    cmd = ["colab", "--config", str(cfg)] + args
    print(f"[colab] $ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, check=check)


def exec_remote(cfg: Path, session: str, py_code: str, check: bool = True) -> subprocess.CompletedProcess:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(py_code)
        tmp_path = tf.name
    try:
        return run_colab(cfg, ["exec", "-s", session, "--timeout", "0", "-f", tmp_path], check=check)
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=str, default="AUTO", choices=["AUTO", "A100", "L4", "T4"])
    ap.add_argument("--session", type=str, default="sowf-pack2")
    ap.add_argument("--config_path", type=str, default=str(DEFAULT_CFG))
    ap.add_argument("--max_wall_hours", type=float, default=10.0, help="Stop launching new chunks after N hours so VM terminates safely before 12h cap")
    ap.add_argument("--dry_run", action="store_true", default=False)
    a = ap.parse_args()

    LOCAL_OUT.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    cfg = Path(a.config_path)
    zip_path = SCRATCH / f"{a.session}_bundle.zip"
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
        gpu_got = provision_best_gpu(cfg, a.session, a.gpu)
        provisioned = True
        run_colab(cfg, ["usage"], check=False)
        run_colab(cfg, ["upload", "-s", a.session, str(zip_path), "/content/sowf_bundle.zip"])

        # Pre-download CIFAR-100 + FGVC-Aircraft + DINOv2 ViT-B/14 ONCE before parallel workers!
        setup_py = r'''
import os, sys, zipfile, torch, torchvision
os.makedirs("/content/sowf_work", exist_ok=True)
with zipfile.ZipFile("/content/sowf_bundle.zip") as z:
    z.extractall("/content/sowf_work")
os.makedirs("/content/data/cifar100", exist_ok=True)
os.makedirs("/content/sowf_out", exist_ok=True)
os.makedirs("/content/logs", exist_ok=True)
dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
print(f"[SETUP] GPU={dev} ({vram_gb:.1f} GB VRAM) | CPUs={os.cpu_count()}", flush=True)
torchvision.datasets.CIFAR100(root="/content/data/cifar100", train=True, download=True)
torchvision.datasets.CIFAR100(root="/content/data/cifar100", train=False, download=True)
print("[SETUP] CIFAR-100 ready. Downloading FGVC-Aircraft...", flush=True)
try:
    torchvision.datasets.FGVCAircraft(root="/content/data", split="trainval", download=True)
    ok_air = os.path.isfile("/content/data/fgvc-aircraft-2013b/data/images_variant_trainval.txt")
    print(f"[SETUP] FGVC-Aircraft ready={ok_air}", flush=True)
except Exception as e:
    print(f"[SETUP] WARN FGVC-Aircraft download failed: {e}", flush=True)
sys.path.insert(0, "/content/sowf_work")
os.chdir("/content/sowf_work")
from backbone_adapter import load_backbone
_ = load_backbone("dinov2_vitb14", pretrained=True)
print("[SETUP] DINOv2 ViT-B/14 cached cleanly! Ready for parallel workers.", flush=True)
'''
        exec_remote(cfg, a.session, setup_py)

        host_max_par = 4 if gpu_got == "A100" else (3 if gpu_got == "L4" else 2)
        for wname, jobs in WAVES:
            pending = [(tr, rn, fl) for tr, rn, fl in jobs if not (LOCAL_OUT / rn / "summary.json").is_file()]
            if not pending:
                print(f"[SKIP WAVE] {wname} already downloaded locally.", flush=True)
                continue

            for ci in range(0, len(pending), host_max_par):
                elapsed_hrs = (time.time() - t_all) / 3600.0
                if elapsed_hrs >= a.max_wall_hours:
                    print(f"[TIME CAP] Reached {elapsed_hrs:.2f}h >= {a.max_wall_hours}h cap; stopping cleanly to save CU.", flush=True)
                    return
                chunk_jobs = pending[ci:ci + host_max_par]
                cname = f"{wname}_c{ci // host_max_par}"
                t_w = time.time()
                print(f"\n================ LAUNCHING {cname} ({len(chunk_jobs)} parallel on {gpu_got}) ================", flush=True)
                wave_py = f'''
import os, subprocess, sys, time, torch
os.chdir("/content/sowf_work")
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env["SIMGCD_CIFAR100_ROOT"] = "/content/data/cifar100"
env["SIMGCD_AIRCRAFT_ROOT"] = "/content/data/fgvc-aircraft-2013b"
env["OMP_NUM_THREADS"] = "2"
env["MKL_NUM_THREADS"] = "2"
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
max_par = 4 if vram_gb >= 35.0 else (3 if vram_gb >= 21.0 else (2 if vram_gb >= 14.0 else 1))
jobs = {chunk_jobs!r}
print(f"[{cname}] VRAM={{vram_gb:.1f}}GB -> max_parallel={{max_par}} for {{len(jobs)}} jobs", flush=True)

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
        alive = [(rn, p, lf, lp) for rn, p, lf, lp in procs if p.poll() is None]
        if not alive:
            break
        time.sleep(60)
        elapsed = (time.time() - t0) / 60.0
        parts = []
        for rn, p, lf, lp in procs:
            st = "RUN" if p.poll() is None else f"RC={{p.returncode}}"
            try:
                lines = [l.strip() for l in open(lp, encoding="utf-8", errors="replace").read().splitlines() if l.strip()]
                last = next((l for l in reversed(lines) if ("ep " in l or "MILESTONE" in l or "DONE" in l)), lines[-1] if lines else "")
            except Exception:
                last = ""
            parts.append(f"{{rn}}[{{st}}]: {{last[:72]}}")
        print(f"  [t={{elapsed:5.1f}}m] " + " | ".join(parts), flush=True)

    for rn, p, lf, lp in procs:
        lf.close()
        print(f"  [FINISHED] {{rn}} rc={{p.returncode}}", flush=True)
        try:
            for l in open(lp, encoding="utf-8", errors="replace").read().splitlines():
                if any(k in l for k in ("[MILESTONE", "[DONE]", "Traceback", "Error")):
                    print(f"    {{rn}} | {{l}}", flush=True)
        except Exception:
            pass

for _, rname, _ in jobs:
    p_mmf = subprocess.Popen(
        [sys.executable, "-u", "sowf_a6000/eval_full_mmf.py", "--out_root", "/content/sowf_out", "--filter", rname, "--include_du"],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    for l in p_mmf.stdout:
        if any(k in l for k in (rname, "Run Name", "----")):
            print(l, end="", flush=True)
    p_mmf.wait()
'''
                exec_remote(cfg, a.session, wave_py)

                for _, rname, _ in chunk_jobs:
                    ldir = LOCAL_OUT / rname
                    ldir.mkdir(parents=True, exist_ok=True)
                    for fn in ("summary.json", "epoch_curve.csv", "final_features.npz"):
                        run_colab(cfg, ["download", "-s", a.session, f"/content/sowf_out/{rname}/{fn}", str(ldir / fn)], check=False)
                    run_colab(cfg, ["download", "-s", a.session, f"/content/logs/{rname}.log", str(ldir / f"{rname}.log")], check=False)
                run_colab(cfg, ["download", "-s", a.session, "/content/sowf_out/full_mmf_table.csv", str(LOCAL_OUT / f"mmf_{cname}.csv")], check=False)
                run_colab(cfg, ["usage"], check=False)
                print(f"[CHUNK SAVED] {cname} in {(time.time() - t_w) / 60.0:.1f} min -> {LOCAL_OUT}", flush=True)

        print(f"\n[COLAB PACK 2 DONE] total wall time = {(time.time() - t_all) / 60.0:.1f} min", flush=True)
    finally:
        if provisioned:
            print(f"[CLEANUP] Stopping Colab VM '{a.session}' to protect Compute Units...", flush=True)
            run_colab(cfg, ["stop", "-s", a.session], check=False)
            run_colab(cfg, ["usage"], check=False)


if __name__ == "__main__":
    main()
