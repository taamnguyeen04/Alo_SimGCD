"""CPU checks of step 13 (v13) before any GPU time, under 1 minute.
  python 02_check_v13.py --work worktree_v8 --old_dir ..\\v12
Checks: (1) the prototype loss is byte-identical to step 12; (2) old packs and commands are unchanged; (3) the new commands: ImageNet-100-LT = the model as it ran
on CIFAR-100-LT, Herbarium differs from it only in the schedule, no --imb_ratio, no SW-GCD, SelEx with its authors' settings; (4) stop and resume are in both
trainers and the check epochs are 60 and 30; (5) the split files give the class counts.
"""
import argparse
import importlib.util
import os
import pickle
import sys
import types
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
HERE = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


class _NoModal(types.ModuleType):
    def __getattr__(self, name):
        return self

    def __call__(self, *x, **k):
        return x[0] if len(x) == 1 and callable(x[0]) and not k else self


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(HERE / "worktree_v8"))
    ap.add_argument("--old_dir", default=str(HERE.parent / "v12"))
    a = ap.parse_args()
    work, old, ok = Path(a.work).resolve(), Path(a.old_dir).resolve(), True

    def say(cond, msg):
        nonlocal ok
        ok = ok and bool(cond)
        print(("[PASS] " if cond else "[FAIL] ") + msg, flush=True)

    norm = lambda p: Path(p).read_bytes().replace(b"\r\n", b"\n")
    say(norm(work / "sowf_a6000" / "proto_evidence.py") == norm(old / "proto_evidence.py"), "proto_evidence.py is identical to step 12")
    sys.modules["modal"] = _NoModal("modal")
    mo, mn = load(old / "modal_v8.py", "modal_old"), load(HERE / "modal_v8.py", "modal_new")
    arm = lambda j: j if "arm" in j else dict(j, arm="ood")
    say(all(mo.PACKS[k] == mn.PACKS.get(k) and all(mo.command(arm(j)) == mn.command(arm(j)) for j in mo.PACKS[k]) for k in mo.PACKS),
        f"the {len(mo.PACKS)} old packs and their commands are unchanged")

    kg = load(HERE / "kaggle_v13.py", "kaggle_v13")
    cmd = {j["run_name"]: mn.command(j) for js in mn.PACKS.values() for j in map(arm, js)}

    def opts(c):
        """Command as {flag: value}, without the names of the run and the seed."""
        o, i = {"script": c[2] if c[1] == "-u" else c[1]}, 0
        while i < len(c):
            if c[i].startswith("--"):
                v = c[i + 1] if i + 1 < len(c) and not c[i + 1].startswith("--") else True
                o[c[i]] = v
            i += 1
        return {k: v for k, v in o.items() if k not in ("--run_name", "--seed", "--out_root")}

    differ = lambda x, y: {k: (x.get(k), y.get(k)) for k in set(x) | set(y) if x.get(k) != y.get(k)}
    job = {j["run_name"]: j for js in mn.PACKS.values() for j in js}
    # our two versions as they ran on CIFAR-100-LT. The Aircraft command also has other --sowf_* / --anchor_alpha values, which only SW-GCD reads (it is off)
    bad, n_runs, ref = [], 0, {"free": opts(cmd["v11_c100_s0_100ep_pt11_free"]), "w30l": opts(cmd["v10_c100_s0_100ep_pt9_w30l"])}
    for md, air in (("free", "v11_air_s0_100ep_pt11_free"), ("w30l", "v9_air_s0_100ep_pt9_w30l")):
        if any(not x.startswith("--sowf_") for x in set(differ(ref[md], opts(cmd[air]))) - {"--dataset", "--imb_ratio", "--anchor_alpha"}):
            bad.append(f"{md} is not one model: {differ(ref[md], opts(cmd[air]))}")
    if differ(ref["free"], ref["w30l"]) != {"--pe_free": ("5", None)}:
        bad.append(f"the two versions differ in more than --pe_free 5: {differ(ref['free'], ref['w30l'])}")
    for md, k, pack, runs in [(md, k, *v) for md in kg.MODELS for k, v in kg.make_plan(md).items()]:
        locked, ours, sim = ref[md], *kg.MODELS[md]
        for n in runs:
            c = cmd[n]
            o, herb = opts(c), "_herb_" in n
            n_runs += 1
            if "--imb_ratio" in c:
                bad.append(n + ": --imb_ratio given")
            if c[c.index("--srd_weight") + 1] != "0.0":
                bad.append(n + ": SW-GCD on")
            if c[c.index("--dataset") + 1] != ("herbarium_19" if herb else "imagenet_100"):
                bad.append(n + ": wrong dataset")
            if n.endswith("selex") and ("--official_selex" not in c or "train_selex_killtest.py" not in " ".join(c)):
                bad.append(n + ": wrong SelEx command")
            if "simgcd" in n and (c[c.index("--memax_weight") + 1] if "--memax_weight" in c else "") != "1":
                bad.append(n + ": memax_weight is not the authors' value")
            if bool(job[n].get("stop")) != (k == 0 or k >= 13) or (k >= 13 and job[n]["stop"] != (30 if herb else 60)):
                bad.append(n + ": wrong check epoch")
            if k <= 1:
                continue
            if c[c.index("--seed") + 1] != n.split("_")[2][1:]:
                bad.append(n + ": wrong seed")
            if o["--epochs"] != ("50" if herb else "20" if n.endswith("selex") else "200" if n.endswith("bacon_orig") else "100"):
                bad.append(n + ": wrong number of epochs")
            pe = {x: v for x, v in o.items() if x.startswith("--pe_")}
            want = {x: v for x, v in locked.items() if x.startswith("--pe_")}
            if herb:
                want.update({"--pe_start": "20", "--pe_ramp": "5"})
            if n.endswith((ours, sim)):
                if pe != want:
                    bad.append(f"{n}: prototype settings differ from the locked model {differ(pe, want)}")
                base = opts(cmd[n.replace(ours, "bacon").replace(sim, "simgcd")])
                if any(not x.startswith("--pe_") and x != "--dump_milestone_npz" for x in differ(o, base)):
                    bad.append(f"{n}: differs from its host in more than the prototype loss")
            elif pe:
                bad.append(n + ": a baseline has the prototype loss")
            if n.endswith("bacon_orig") and (o["--batch_size"], o["--known_sampling_power"], o["--novel_sampling_power"], o["--freq_ema"], o["--dist_power"]) != ("256", "0", "0.5", "0", "1.1"):
                bad.append(n + ": not the settings of the authors' run_imagenet100.sh")
            if n.endswith(ours):
                x = set(differ(o, locked)) - {"--dataset", "--imb_ratio", "--eval_epochs"} - ({"--epochs", "--pe_start", "--pe_ramp"} if herb else set())
                if x:
                    bad.append(f"{n}: differs from the locked model in {sorted(x)}")
    say(not bad, f"{n_runs} step-13 commands (both versions) " + (str(bad) if bad else "as planned: the model as on CIFAR-100-LT (Herbarium: 50 epochs, start 20, ramp 5), check at epoch 60 / 30, no --imb_ratio, no SW-GCD, SimGCD with the authors' memax_weight"))

    t = (work / "sowf_a6000" / "train_simgcd_v8.py").read_text(encoding="utf-8")
    b = (work / "sowf_a6000" / "train_bacon_v8.py").read_text(encoding="utf-8")
    say(all("--stop_epoch" in x and "--resume" in x and "save_state(" in x and "load_state(" in x for x in (t, b)) and (work / "sowf_a6000" / "resume_ckpt.py").is_file(), "both trainers can stop, save and resume")
    say("float(args.memax_weight) * me_max" in t and "2.0 * me_max" not in t, "SimGCD trainer reads --memax_weight")
    sp = work / "splits" / "imagenet100"
    n = {f: [int(x.split()[1]) for x in open(sp / f, encoding="utf-8") if x.strip()] if (sp / f).is_file() else [] for f in kg.SPLIT_FILES[:2]}
    tr, te = n.values()
    cnt = [tr.count(c) for c in range(100)]
    say(len(tr) == 12205 and len(te) == 5000 and all(te.count(c) == 50 for c in range(100)) and min(cnt) >= 1,
        f"ImageNet-100-LT lists: {len(tr)} train images, {max(cnt)} to {min(cnt)} per class, {len(te)} balanced test images")
    f = work / "data" / "ssb_splits" / "herbarium_19_class_splits.pkl"
    kn = nv = ()
    if f.is_file():
        with open(f, "rb") as fh:
            d = pickle.load(fh)
        kn, nv = d["Old"], d["New"]
    say(len(kn) == 341 and len(nv) == 342 and not set(kn) & set(nv), f"Herbarium 19 class split: {len(kn)} Known, {len(nv)} Novel")
    print("ALL PASS" if ok else "SOMETHING FAILED: stop and report", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
