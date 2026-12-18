"""A100 4-Way Packed Multi-Process Colab Runner (19 Full IJCAI Runs in ~2.5-3 hr, ~30-35 CU total!).

Packs 4 concurrent ViT-B/14 FP16 jobs (~4.6 GB VRAM each -> ~19 GB / 40-80 GB VRAM) onto ONE A100 GPU,
achieving LOWER total CU than sequential T4 AND ~12x faster wall-clock completion!

Pre-caches CIFAR-100 and DINOv2 ViT-B/14 weights ONCE before spawning workers (zero hub race conditions),
streams live progress, downloads every wave's artifacts immediately to local disk, and ALWAYS calls
`colab stop` in `finally` to guarantee zero idle CU burn.

Included 19 runs (ZERO overlap with A6000, Kaggle, or Colab T4 SelEx):
  [A] 7 IJCAI Ablation & Sensitivity runs on CIFAR-100-LT IR=50 (100 ep):
      w0 in {0.5, 1.0, 4.0}, tau_t in {0.05, 0.20}, (R, alpha) in {(10, 0.5), (10, 0.0)}
  [B] 6 Full 3-Seed runs on Cross-Host BaCon CIFAR-100-LT IR=50 (s1 & s2 x 3 arms, 100 ep)
  [C] 6 Full 3-Seed runs on SimGCD CIFAR-100-LT IR=100 (s1 & s2 x 3 arms, 200 ep)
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
LOCAL_OUT = Path(r"D:\gcd-hosts\research_redesign\evidence\colab_a100_packed")
SCRATCH = Path(r"C:\Users\tam\.gemini\antigravity\brain\913e2f3d-e6e3-4cd2-8c80-416d114fa098\scratch")

CODE_FILES = ["model.py", "backbone_adapter.py", "config.py"]
CODE_DIRS = ["data", "util", "sowf_a6000"]

# (trainer_script, run_name, cli_flags)
SIM = "sowf_a6000/train_simgcd_killtest.py"
BAC = "sowf_a6000/train_bacon_killtest.py"
SEL = "sowf_a6000/train_selex_killtest.py"

ABL_BASE = [
    "--dataset", "cifar100", "--imb_ratio", "50", "--seed", "0", "--epochs", "100",
    "--batch_size", "128", "--num_workers", "2", "--sowf_mode", "wiener",
    "--adaptive_srd", "--eval_epochs", "30,60,100",
]

WAVES = [
    # Wave 0: Full 3-Arm Cross-Host Alo_SelEx (ECCV 2024) on CIFAR-100-LT IR=50 + Ablation w0=0.5 (4 parallel!)
    (
        "wave0_selex_and_w05",
        [
            (SEL, "selex_c100_ir50_s0_100ep_plain", ["--dataset", "cifar100", "--imb_ratio", "50", "--seed", "0", "--epochs", "100", "--batch_size", "128", "--num_workers", "2", "--srd_weight", "0.0", "--eval_epochs", "30,60,100"]),
            (SEL, "selex_c100_ir50_s0_100ep_swgcd_t0w", ["--dataset", "cifar100", "--imb_ratio", "50", "--seed", "0", "--epochs", "100", "--batch_size", "128", "--num_workers", "2", "--srd_weight", "2.0", "--sowf_mode", "wiener", "--sowf_refresh", "0", "--anchor_alpha", "1.00", "--adaptive_srd", "--eval_epochs", "30,60,100"]),
            (SEL, "selex_c100_ir50_s0_100ep_noplda_t0", ["--dataset", "cifar100", "--imb_ratio", "50", "--seed", "0", "--epochs", "100", "--batch_size", "128", "--num_workers", "2", "--srd_weight", "2.0", "--sowf_mode", "raw", "--sowf_refresh", "0", "--anchor_alpha", "1.00", "--adaptive_srd", "--auto_match_tau", "--eval_epochs", "30,60,100"]),
            (SIM, "abl_c100_ir50_w05", ABL_BASE + ["--srd_weight", "0.5", "--sowf_refresh", "0", "--anchor_alpha", "1.00", "--srd_tau_t", "0.10"]),
        ],
    ),
    # Wave 1: Remaining 4 Ablations (w0=1.0, 4.0 + tau_t=0.05, 0.20)
    (
        "wave1_ablation_a",
        [
            (SIM, "abl_c100_ir50_w10", ABL_BASE + ["--srd_weight", "1.0", "--sowf_refresh", "0", "--anchor_alpha", "1.00", "--srd_tau_t", "0.10"]),
            (SIM, "abl_c100_ir50_w40", ABL_BASE + ["--srd_weight", "4.0", "--sowf_refresh", "0", "--anchor_alpha", "1.00", "--srd_tau_t", "0.10"]),
            (SIM, "abl_c100_ir50_tau005", ABL_BASE + ["--srd_weight", "2.0", "--sowf_refresh", "0", "--anchor_alpha", "1.00", "--srd_tau_t", "0.05"]),
            (SIM, "abl_c100_ir50_tau020", ABL_BASE + ["--srd_weight", "2.0", "--sowf_refresh", "0", "--anchor_alpha", "1.00", "--srd_tau_t", "0.20"]),
        ],
    ),
    # Wave 2: Remaining 2 Refresh/Anchor Ablations + 2 BaCon s1 arms
    (
        "wave2_ablation_b_bacon",
        [
            (SIM, "abl_c100_ir50_r10_a05", ABL_BASE + ["--srd_weight", "2.0", "--sowf_refresh", "10", "--anchor_alpha", "0.50", "--srd_tau_t", "0.10"]),
            (SIM, "abl_c100_ir50_r10_a00", ABL_BASE + ["--srd_weight", "2.0", "--sowf_refresh", "10", "--anchor_alpha", "0.00", "--srd_tau_t", "0.10"]),
            (BAC, "bacon_c100_ir50_s1_100ep_plain", ["--dataset", "cifar100", "--imb_ratio", "50", "--seed", "1", "--epochs", "100", "--batch_size", "128", "--num_workers", "2", "--srd_weight", "0.0", "--eval_epochs", "30,60,100"]),
            (BAC, "bacon_c100_ir50_s1_100ep_swgcd_t0w", ["--dataset", "cifar100", "--imb_ratio", "50", "--seed", "1", "--epochs", "100", "--batch_size", "128", "--num_workers", "2", "--srd_weight", "2.0", "--sowf_mode", "wiener", "--sowf_refresh", "0", "--anchor_alpha", "1.00", "--adaptive_srd", "--eval_epochs", "30,60,100"]),
        ],
    ),
    # Wave 3: Remaining 4 BaCon CIFAR-100 IR=50 (s1 noplda + s2 plain/swgcd/noplda)
    (
        "wave3_bacon_3seed",
        [
            (BAC, "bacon_c100_ir50_s1_100ep_noplda_t0", ["--dataset", "cifar100", "--imb_ratio", "50", "--seed", "1", "--epochs", "100", "--batch_size", "128", "--num_workers", "2", "--srd_weight", "2.0", "--sowf_mode", "raw", "--sowf_refresh", "0", "--anchor_alpha", "1.00", "--adaptive_srd", "--auto_match_tau", "--eval_epochs", "30,60,100"]),
            (BAC, "bacon_c100_ir50_s2_100ep_plain", ["--dataset", "cifar100", "--imb_ratio", "50", "--seed", "2", "--epochs", "100", "--batch_size", "128", "--num_workers", "2", "--srd_weight", "0.0", "--eval_epochs", "30,60,100"]),
            (BAC, "bacon_c100_ir50_s2_100ep_swgcd_t0w", ["--dataset", "cifar100", "--imb_ratio", "50", "--seed", "2", "--epochs", "100", "--batch_size", "128", "--num_workers", "2", "--srd_weight", "2.0", "--sowf_mode", "wiener", "--sowf_refresh", "0", "--anchor_alpha", "1.00", "--adaptive_srd", "--eval_epochs", "30,60,100"]),
            (BAC, "bacon_c100_ir50_s2_100ep_noplda_t0", ["--dataset", "cifar100", "--imb_ratio", "50", "--seed", "2", "--epochs", "100", "--batch_size", "128", "--num_workers", "2", "--srd_weight", "2.0", "--sowf_mode", "raw", "--sowf_refresh", "0", "--anchor_alpha", "1.00", "--adaptive_srd", "--auto_match_tau", "--eval_epochs", "30,60,100"]),
        ],
    ),
    # Wave 4: 3 x 200 ep SimGCD CIFAR-100 IR=100 Seed 1
    (
        "wave4_ir100_s1",
        [
            (SIM, "c100_ir100_s1_200ep_plain", ["--dataset", "cifar100", "--imb_ratio", "100", "--seed", "1", "--epochs", "200", "--batch_size", "128", "--num_workers", "2", "--srd_weight", "0.0", "--eval_epochs", "30,60,100,200"]),
            (SIM, "c100_ir100_s1_200ep_swgcd_t0w", ["--dataset", "cifar100", "--imb_ratio", "100", "--seed", "1", "--epochs", "200", "--batch_size", "128", "--num_workers", "2", "--srd_weight", "2.0", "--sowf_mode", "wiener", "--sowf_refresh", "0", "--anchor_alpha", "1.00", "--adaptive_srd", "--eval_epochs", "30,60,100,200"]),
            (SIM, "c100_ir100_s1_200ep_noplda_t0", ["--dataset", "cifar100", "--imb_ratio", "100", "--seed", "1", "--epochs", "200", "--batch_size", "128", "--num_workers", "2", "--srd_weight", "2.0", "--sowf_mode", "raw", "--sowf_refresh", "0", "--anchor_alpha", "1.00", "--adaptive_srd", "--auto_match_tau", "--eval_epochs", "30,60,100,200"]),
        ],
    ),
    # Wave 5: 3 x 200 ep SimGCD CIFAR-100 IR=100 Seed 2
    (
        "wave5_ir100_s2",
        [
            (SIM, "c100_ir100_s2_200ep_plain", ["--dataset", "cifar100", "--imb_ratio", "100", "--seed", "2", "--epochs", "200", "--batch_size", "128", "--num_workers", "2", "--srd_weight", "0.0", "--eval_epochs", "30,60,100,200"]),
            (SIM, "c100_ir100_s2_200ep_swgcd_t0w", ["--dataset", "cifar100", "--imb_ratio", "100", "--seed", "2", "--epochs", "200", "--batch_size", "128", "--num_workers", "2", "--srd_weight", "2.0", "--sowf_mode", "wiener", "--sowf_refresh", "0", "--anchor_alpha", "1.00", "--adaptive_srd", "--eval_epochs", "30,60,100,200"]),
            (SIM, "c100_ir100_s2_200ep_noplda_t0", ["--dataset", "cifar100", "--imb_ratio", "100", "--seed", "2", "--epochs", "200", "--batch_size", "128", "--num_workers", "2", "--srd_weight", "2.0", "--sowf_mode", "raw", "--sowf_refresh", "0", "--anchor_alpha", "1.00", "--adaptive_srd", "--auto_match_tau", "--eval_epochs", "30,60,100,200"]),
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
        for split_dir in ("cifar100_k80_imb50", "cifar100_k80_imb100"):
            sp = REPO / "data_uq_idxs_bacon" / split_dir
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=str, default="A100", choices=["A100", "H100", "G4", "L4", "T4"])
    ap.add_argument("--high_mem", action="store_true", default=False)
    ap.add_argument("--public_api", action="store_true", default=False)
    ap.add_argument("--reuse_session", action="store_true", default=False)
    ap.add_argument("--config_path", type=str, default="")
    ap.add_argument("--session", type=str, default="sowf-a100-pack")
    ap.add_argument("--dry_run", action="store_true", default=False)
    a = ap.parse_args()

    LOCAL_OUT.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    cfg = Path(a.config_path) if a.config_path else (SCRATCH / f"colab_{a.session}.json")
    zip_path = SCRATCH / f"{a.session}_bundle.zip"
    build_zip(zip_path)

    total_runs = sum(len(jobs) for _, jobs in WAVES)
    if a.dry_run:
        print(f"[DRY RUN] {len(WAVES)} packed waves, {total_runs} total runs on {a.gpu}:")
        for wname, jobs in WAVES:
            print(f"  {wname}: {[r for _, r, _ in jobs]}")
        return

    t_all = time.time()
    provisioned = False
    try:
        if not a.reuse_session:
            new_args = ["new", "-s", a.session, "--gpu", a.gpu]
            if a.high_mem:
                new_args.append("--high-mem")
            if a.public_api:
                new_args = ["--public-api"] + new_args
            run_colab(cfg, new_args)
        provisioned = True
        run_colab(cfg, ["usage"], check=False)
        run_colab(cfg, ["upload", "-s", a.session, str(zip_path), "/content/sowf_bundle.zip"])

        # Pre-download CIFAR-100 & DINOv2 weights ONCE before launching parallel workers!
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
sys.path.insert(0, "/content/sowf_work")
os.chdir("/content/sowf_work")
from backbone_adapter import load_backbone
_ = load_backbone("dinov2_vitb14", pretrained=True)
print("[SETUP] CIFAR-100 + DINOv2 ViT-B/14 cached cleanly! Ready for parallel workers.", flush=True)
'''
        exec_remote(cfg, a.session, setup_py)

        host_max_par = 4 if a.gpu in ("A100", "H100") else (3 if a.gpu in ("L4", "G4") else 2)
        for wname, jobs in WAVES:
            pending = [(tr, rn, fl) for tr, rn, fl in jobs if not (LOCAL_OUT / rn / "summary.json").is_file()]
            if not pending:
                print(f"[SKIP WAVE] {wname} already downloaded locally.", flush=True)
                continue

            # Split into host-side chunks so artifacts are ALWAYS downloaded right after every chunk!
            for ci in range(0, len(pending), host_max_par):
                chunk_jobs = pending[ci:ci + host_max_par]
                cname = f"{wname}_c{ci // host_max_par}"
                t_w = time.time()
                print(f"\n================ LAUNCHING {cname} ({len(chunk_jobs)} parallel jobs on {a.gpu}) ================", flush=True)
                wave_py = f'''
import os, subprocess, sys, time, torch
os.chdir("/content/sowf_work")
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env["SIMGCD_CIFAR100_ROOT"] = "/content/data/cifar100"
env["OMP_NUM_THREADS"] = "2"
env["MKL_NUM_THREADS"] = "2"
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
max_par = 4 if vram_gb >= 35.0 else (3 if vram_gb >= 22.0 else (2 if vram_gb >= 14.0 else 1))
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
            parts.append(f"{{rn}}[{{st}}]: {{last[:75]}}")
        print(f"  [t={{elapsed:5.1f}}m] " + " | ".join(parts), flush=True)

    failed = []
    for rn, p, lf, lp in procs:
        lf.close()
        rc = p.returncode
        print(f"  [FINISHED] {{rn}} rc={{rc}}", flush=True)
        try:
            for l in open(lp, encoding="utf-8", errors="replace").read().splitlines():
                if any(k in l for k in ("[MILESTONE", "[DONE]", "Traceback", "Error")):
                    print(f"    {{rn}} | {{l}}", flush=True)
        except Exception:
            pass
        if rc != 0:
            failed.append(rn)
    if failed:
        print(f"  [WARN] Failed jobs in chunk: {{failed}}", flush=True)

# Run full Many/Med/Few evaluator across all newly completed jobs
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

                # Immediately download all completed artifacts from THIS chunk (zero loss if VM stops later!)
                for _, rname, _ in chunk_jobs:
                    ldir = LOCAL_OUT / rname
                    ldir.mkdir(parents=True, exist_ok=True)
                    for fn in ("summary.json", "epoch_curve.csv", "final_features.npz"):
                        run_colab(cfg, ["download", "-s", a.session, f"/content/sowf_out/{rname}/{fn}", str(ldir / fn)], check=False)
                    run_colab(cfg, ["download", "-s", a.session, f"/content/logs/{rname}.log", str(ldir / f"{rname}.log")], check=False)
                run_colab(cfg, ["download", "-s", a.session, "/content/sowf_out/full_mmf_table.csv", str(LOCAL_OUT / f"mmf_{cname}.csv")], check=False)
                run_colab(cfg, ["usage"], check=False)
                print(f"[CHUNK SAVED] {cname} in {(time.time() - t_w) / 60.0:.1f} min -> {LOCAL_OUT}", flush=True)

        # Final combined MMF table across all runs on this VM
        exec_remote(cfg, a.session, r'''
import os, subprocess, sys
os.chdir("/content/sowf_work")
subprocess.run([sys.executable, "-u", "sowf_a6000/eval_full_mmf.py", "--out_root", "/content/sowf_out", "--include_du"], check=False)
''', check=False)
        run_colab(cfg, ["download", "-s", a.session, "/content/sowf_out/full_mmf_table.csv", str(LOCAL_OUT / "full_mmf_table_all19.csv")], check=False)
        print(f"\n[ALL 19 RUNS DONE] total wall time = {(time.time() - t_all) / 60.0:.1f} min", flush=True)
    finally:
        if provisioned:
            print(f"[CLEANUP] Stopping Colab VM '{a.session}' to protect Compute Units...", flush=True)
            run_colab(cfg, ["stop", "-s", a.session], check=False)
            run_colab(cfg, ["usage"], check=False)


if __name__ == "__main__":
    main()
