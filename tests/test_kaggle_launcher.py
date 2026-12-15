"""Tests for kaggle_push.py / kaggle_run_simgcd.py (no Kaggle account needed)."""
import base64
import io
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import kaggle_run_simgcd as R  # noqa: E402


def _push(*args):
    return subprocess.run([sys.executable, str(REPO / "kaggle_push.py"), *args, "--dry-run",
                           "--kaggle-user", "tester"], cwd=str(REPO), capture_output=True, text=True)


@pytest.mark.parametrize("args", [
    ["--dataset-name", "cub", "--imb-ratio", "10", "--config", "Base"],
    ["--dataset-name", "cub", "--imb-ratio", "10", "--config", "Full", "--use-momentum-teacher"],
    ["--dataset-name", "cars", "--imb-ratio", "10", "--config", "Prototype_Tailaware", "--aux-detach-global"],
    ["--dataset-name", "aircraft", "--config", "XCE"],
])
def test_push_dry_run_builds_valid_kernel(args, tmp_path):
    r = _push(*args)
    assert r.returncode == 0, r.stdout + r.stderr
    staging = REPO / "build_kaggle_kernel"
    script = (staging / "run_script.py").read_text(encoding="utf-8")
    b64 = re.search(r'BUNDLE_B64 = """(.*?)"""', script, re.S).group(1)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(b64))) as z:
        names = set(z.namelist())
        z.extractall(tmp_path)
    for f in ("train.py", "lpft.py", "part_modules.py", "dist_est.py", "kaggle_run_simgcd.py", "data/get_datasets.py",
              "data/ssb_splits/cub_osr_splits.pkl", "util/cluster_and_log_utils.py"):
        assert f in names, f
    if "--imb-ratio" in args:
        assert any(n.startswith("data_uq_idxs_bacon/") for n in names)
    # the unpacked bundle validates its own command (what Kaggle will run)
    runner = [a for a in re.search(r"cmd = \[sys.executable\] \+ (\[.*\])", script).group(1)
              .strip("[]").replace('"', "").split(", ")]
    v = subprocess.run([sys.executable, str(tmp_path / runner[0]), *runner[1:], "--dry-run"],
                       cwd=str(tmp_path), capture_output=True, text=True)
    assert v.returncode == 0, v.stdout + v.stderr
    assert "--exact_log_dir" in v.stdout and "--eval_primary" in v.stdout


@pytest.mark.parametrize("args", [
    ["--dataset-name", "cifar100", "--imb-ratio", "20", "--config", "Base"],     # imb not wired
    ["--dataset-name", "cub", "--imb-ratio", "7", "--config", "Base"],           # split missing
    ["--dataset-name", "cub", "--config", "Base", "--aux-detach-global"],        # detach without parts
    ["--dataset-name", "herbarium19", "--config", "Base"],                       # not wired on Kaggle
])
def test_push_refuses_bad_requests(args):
    assert _push(*args).returncode != 0


def _touch(p, text=""):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def test_finders_and_shims(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "SHIM", tmp_path / "shim")
    inp = tmp_path / "input"
    # CUB under a non-standard folder name -> shim parent/CUB_200_2011
    for f in ("images.txt", "image_class_labels.txt", "train_test_split.txt"):
        _touch(inp / "gcd-data" / "cub" / "CUB" / f)
    (inp / "gcd-data" / "cub" / "CUB" / "images").mkdir()
    # Cars, scattered official files
    _touch(inp / "cars" / "devkit_x" / "cars_train_annos.mat")
    _touch(inp / "cars" / "devkit_x" / "cars_test_annos_withlabels.mat")
    _touch(inp / "cars" / "imgs" / "cars_train" / "00001.jpg")
    _touch(inp / "cars" / "imgs" / "cars_test" / "00001.jpg")
    # Aircraft + CIFAR-100
    _touch(inp / "air" / "fgvc-aircraft-2013b" / "data" / "images_variant_trainval.txt")
    (inp / "c100" / "cifar-100-python").mkdir(parents=True)
    dirs, files = R.scan_roots([inp])

    cub = R.locate_cub(dirs, files)
    assert (cub / "CUB_200_2011" / "images.txt").is_file()
    cars = R.locate_scars(dirs, files)
    assert (cars / "devkit" / "cars_train_annos.mat").exists() and (cars / "cars_train" / "00001.jpg").exists()
    assert R.locate_aircraft(dirs, files) == inp / "air" / "fgvc-aircraft-2013b"
    assert R.FINDERS["cifar100"](dirs, files) == inp / "c100"

    # official CUB folder name -> parent, no shim
    for f in ("images.txt", "image_class_labels.txt", "train_test_split.txt"):
        _touch(tmp_path / "in2" / "CUB_200_2011" / f)
    (tmp_path / "in2" / "CUB_200_2011" / "images").mkdir()
    d2, f2 = R.scan_roots([tmp_path / "in2"])
    assert R.locate_cub(d2, f2) == tmp_path / "in2"


@pytest.mark.parametrize("recipe,expected_flags", [
    ("m1", ["--head_warmup_epochs", "5", "--bb_ramp_epochs", "3", "--bb_lr_scale", "0.2"]),
    ("hw", ["--head_warmup_epochs", "5", "--bb_ramp_epochs", "3", "--bb_lr_scale", "1.0"]),
    ("lr02", ["--head_warmup_epochs", "0", "--bb_ramp_epochs", "0", "--bb_lr_scale", "0.2"]),
])
def test_push_dry_run_with_lpft_recipe(recipe, expected_flags, tmp_path):
    r = _push("--dataset-name", "cub", "--imb-ratio", "10", "--config", "Prototype_Tailaware",
              "--recipe", recipe, "--seed", "0")
    assert r.returncode == 0, r.stdout + r.stderr
    assert f"simgcd_cub_Prototype_Tailaware_imb10_s0_{recipe}" in r.stdout
    assert f"simgcd-cub-prototype-tailaware-imb10-s0-{recipe}" in r.stdout

    staging = REPO / "build_kaggle_kernel"
    script = (staging / "run_script.py").read_text(encoding="utf-8")
    b64 = re.search(r'BUNDLE_B64 = """(.*?)"""', script, re.S).group(1)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(b64))) as z:
        assert "lpft.py" in set(z.namelist())
        z.extractall(tmp_path)

    runner = [a for a in re.search(r"cmd = \[sys.executable\] \+ (\[.*\])", script).group(1)
              .strip("[]").replace('"', "").split(", ")]
    v = subprocess.run([sys.executable, str(tmp_path / runner[0]), *runner[1:], "--dry-run"],
                       cwd=str(tmp_path), capture_output=True, text=True)
    assert v.returncode == 0, v.stdout + v.stderr
    expected_sub = " ".join(expected_flags)
    assert expected_sub in v.stdout, v.stdout
    # recipe flags come AFTER CONFIG_MAPPING flags (--use_parts)
    assert v.stdout.index("--use_parts") < v.stdout.index(expected_sub)


def test_collect_results_groups_by_recipe_and_mmf_effrank_drift(tmp_path):
    import csv
    import json
    sys.path.insert(0, str(REPO / "tools"))
    import collect_results as C  # noqa: E402

    def _write_run(name, w, r, s, test_all, du_kf, eff_t, eff_u, drift):
        d = tmp_path / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "effective_config.json").write_text(json.dumps({
            "head_warmup_epochs": w, "bb_ramp_epochs": r, "bb_lr_scale": s,
        }), encoding="utf-8")
        (d / "final_metrics.json").write_text(json.dumps({
            "fix_version": "simgcd-fix-v1",
            "m1_version": "simgcd-m1-v1",
            "bb_rel_drift": drift,
            "effrank": {"test": eff_t, "du": eff_u, "definition": "roy-vetterli"},
            "splits": {
                "test": {"head": {
                    "all": test_all, "old": 0.80, "new": 0.60, "nmi": 0.7, "ari": 0.5,
                    "known_many": 0.85, "known_med": 0.80, "known_few": 0.75,
                    "novel_many": 0.65, "novel_med": 0.60, "novel_few": 0.55,
                }},
                "du": {"head": {
                    "all": 0.65, "old": 0.70, "new": 0.55, "nmi": 0.6, "ari": 0.4,
                    "known_many": 0.75, "known_med": 0.70, "known_few": du_kf,
                    "novel_many": 0.60, "novel_med": 0.55, "novel_few": 0.50,
                }},
            },
        }), encoding="utf-8")

    _write_run("simgcd_cub_Base_imb10_s0", 0, 0, 1.0, 0.70, 0.40, 12.0, 11.0, 0.050)
    _write_run("simgcd_cub_Base_imb10_s1", 0, 0, 1.0, 0.72, 0.44, 14.0, 13.0, 0.070)
    _write_run("simgcd_cub_Base_imb10_s0_m1", 5, 3, 0.2, 0.76, 0.30, 18.0, 17.0, 0.010)
    _write_run("simgcd_cub_Base_imb10_s1_m1", 5, 3, 0.2, 0.78, 0.34, 20.0, 19.0, 0.014)

    rows = C.collect(str(tmp_path), head="head")
    by_rec = {r["recipe"]: r for r in rows}
    assert set(by_rec) == {"off", "M1"}
    assert by_rec["off"]["n"] == 2 and by_rec["off"]["test_all"] == 71.0
    assert by_rec["M1"]["n"] == 2 and by_rec["M1"]["test_all"] == 77.0
    assert by_rec["M1"]["du_known_few"] == 32.0
    assert by_rec["M1"]["test_effrank"] == 19.0 and by_rec["M1"]["du_effrank"] == 18.0
    assert by_rec["M1"]["bb_rel_drift"] == 0.012

    csv_path = tmp_path / "out.csv"
    proc = subprocess.run([sys.executable, str(REPO / "tools" / "collect_results.py"),
                           str(tmp_path), "--head", "head", "--csv", str(csv_path)],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    with open(csv_path, encoding="utf-8") as f:
        parsed = list(csv.DictReader(f))
    assert len(parsed) == 2
    for col in ("recipe", "test_known_few", "test_novel_few", "du_known_few", "du_novel_few",
                "test_effrank", "du_effrank", "bb_rel_drift"):
        assert col in parsed[0]


@pytest.mark.parametrize("extra", [
    ["--dataset-name", "imagenet100", "--config", "Base", "--recipe", "m1"],
    ["--dataset-name", "imagenet_100", "--imb-ratio", "20", "--config", "Base"],
])
def test_push_dry_run_imagenet100_lt(extra, tmp_path):
    import json
    r = _push(*extra, "--seed", "0")
    assert r.returncode == 0, r.stdout + r.stderr
    staging = REPO / "build_kaggle_kernel"
    meta = json.loads((staging / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert "minhtmnguyntrn/imagenet100-cmc" in meta["dataset_sources"]

    script = (staging / "run_script.py").read_text(encoding="utf-8")
    b64 = re.search(r'BUNDLE_B64 = """(.*?)"""', script, re.S).group(1)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(b64))) as z:
        names = set(z.namelist())
        z.extractall(tmp_path)
    assert "data/LT_dataset.py" in names
    assert "splits/imagenet100/imageNet_100_LT_train_cmc.txt" in names
    assert "splits/imagenet100/ImageNet_100_test_cmc.txt" in names

    runner = [a for a in re.search(r"cmd = \[sys.executable\] \+ (\[.*\])", script).group(1)
              .strip("[]").replace('"', "").split(", ")]
    v = subprocess.run([sys.executable, str(tmp_path / runner[0]), *runner[1:], "--dry-run"],
                       cwd=str(tmp_path), capture_output=True, text=True)
    assert v.returncode == 0, v.stdout + v.stderr
    assert "--dataset_name imagenet_100" in v.stdout
    assert "--memax_weight 1.0" in v.stdout


def test_locate_imagenet100_unifies_parts(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "WORK", tmp_path / "work")
    inp = tmp_path / "input" / "imagenet100-cmc"
    for part in range(1, 6):
        syn = f"n{part:08d}"
        _touch(inp / f"imagenet100_cmc_train_part{part:02d}" / "train" / syn / f"{syn}_000000.jpg")
        _touch(inp / f"imagenet100_cmc_val_part{part:02d}" / "val" / syn / f"{syn}_000000.jpg")
    _touch(inp / "imageNet_100_LT_train_cmc.txt", "train/n00000001/n00000001_000000.jpg 0\n")

    dirs, files = R.scan_roots([tmp_path / "input"])
    root = R.locate_imagenet100(dirs, files)
    assert root == tmp_path / "work" / "data" / "imagenet100"
    for part in range(1, 6):
        syn = f"n{part:08d}"
        assert (root / "train" / syn / f"{syn}_000000.jpg").is_file()
        assert (root / "val" / syn / f"{syn}_000000.jpg").is_file()
    assert (root / "imageNet_100_LT_train_cmc.txt").is_file()


def test_imagenet100_lt_loader_protocol_and_rng_isolation(tmp_path, monkeypatch):
    import numpy as np
    import torch
    from types import SimpleNamespace
    from data.get_datasets import get_class_splits, get_datasets
    from util.cluster_and_log_utils import set_args_mmf

    monkeypatch.setenv("SIMGCD_IMAGENET_ROOT", str(tmp_path))
    # Verify training RNG is preserved across fixed BaCon split_seed=416
    np.random.seed(123)
    torch.manual_seed(123)
    exp_np = np.random.rand()
    exp_th = torch.rand(1).item()

    np.random.seed(123)
    torch.manual_seed(123)
    args = SimpleNamespace(dataset_name="imagenet_100", imb_ratio=20, prop_train_labels=0.5, use_ssb_splits=True)
    args = get_class_splits(args)
    args.num_labeled_classes = len(args.train_classes)
    args.num_unlabeled_classes = len(args.unlabeled_classes)
    tr, te, unl_t, dsets = get_datasets("imagenet_100", "train_tf", "test_tf", args)

    assert np.random.rand() == exp_np
    assert torch.rand(1).item() == exp_th

    lab, unl = dsets["train_labelled"], dsets["train_unlabelled"]
    assert len(lab) == 3166 and len(unl) == 9039 and len(lab) + len(unl) == 12205
    assert len(te) == 5000
    assert len(set(lab.uq_idxs) & set(unl.uq_idxs)) == 0
    assert set(lab.targets) == set(range(50))
    assert set(unl.targets) == set(range(100))
    counts = np.bincount(lab.targets + unl.targets, minlength=100)
    assert int(counts.min()) == 6 and int(counts.max()) == 1280
    assert unl_t.transform == "test_tf" and lab.transform == "train_tf"

    set_args_mmf(args, SimpleNamespace(dataset=tr))
    assert len(args.known_many_cls) == 16 and len(args.known_median_cls) == 18 and len(args.known_few_cls) == 16
    assert len(args.unknown_many_cls) == 16 and len(args.unknown_median_cls) == 18 and len(args.unknown_few_cls) == 16


