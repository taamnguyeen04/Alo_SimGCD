"""CPU checks of step 12 (v12) before any GPU time, about 1 minute. D_U labels are read ONLY to print diagnostics.
  python 02_check_v12.py --work worktree_v8 --old_dir ..\\v11 --feats ..\\v9\\runs_r9\\kaggle\\v9_air_s0_100ep_pt9_w30l\\final_features.npz
Checks: (1) the prototype loss file is byte-identical to step 11, so the locked model is unchanged; (2) every old pack and command is unchanged;
(3) nomulti = the locked model with one centre per prototype, nothing else; (4) the new commands; (5) the SelEx trainer has the authors' settings.
"""
import argparse
import importlib.util
import os
import sys
import types
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
import torch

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
    ap.add_argument("--old_dir", default=str(HERE.parent / "v11"))
    ap.add_argument("--feats", required=True)
    a = ap.parse_args()
    work, old_dir, ok = Path(a.work).resolve(), Path(a.old_dir).resolve(), True

    def say(cond, msg):
        nonlocal ok
        ok = ok and bool(cond)
        print(("[PASS] " if cond else "[FAIL] ") + msg, flush=True)

    norm = lambda p: Path(p).read_bytes().replace(b"\r\n", b"\n")
    say(norm(work / "sowf_a6000" / "proto_evidence.py") == norm(old_dir / "proto_evidence.py"), "proto_evidence.py is identical to step 11")

    sys.modules["modal"] = _NoModal("modal")
    mo, mn = load(old_dir / "modal_v8.py", "modal_old"), load(HERE / "modal_v8.py", "modal_new")
    arm = lambda j: j if "arm" in j else dict(j, arm="ood")
    say(all(mo.PACKS[k] == mn.PACKS.get(k) and all(mo.command(arm(j)) == mn.command(arm(j)) for j in mo.PACKS[k]) for k in mo.PACKS),
        f"the {len(mo.PACKS)} old packs and their commands are unchanged")

    sys.path.insert(0, str(work))
    pe = load(work / "sowf_a6000" / "proto_evidence.py", "pe_new")
    z = np.load(a.feats)
    K, C = int(z["num_known"]), int(z["num_classes"])
    xl, yl, xu, lu = z["x_lab"], z["y_lab"].astype(int), z["x_du"], z["logits_du"]
    torch.manual_seed(0)
    item = torch.cat([torch.randint(0, len(xl), (16,)), len(xl) + torch.randint(0, len(xu), (48,))])
    is_lab = item < len(xl)
    labels = torch.where(is_lab, torch.as_tensor(yl)[item.clamp(max=len(xl) - 1)], torch.full_like(item, 10 ** 6))
    zb = (torch.as_tensor(np.vstack([xl, xu]), dtype=torch.float32)[item] + 0.05 * torch.randn(64, xl.shape[1])).repeat(2, 1)
    r = {}
    for multi in (True, False):
        m = pe.ProtoEvidence(K, C, pull="ood", lab_w=0.35, space="raw", novel_slots=2.0, multi=multi)
        m.refresh(xl, yl, xu, seed=0, logits_du=lu)
        x = zb.clone().requires_grad_(True)
        n = len(m.centres)
        loss = m.loss(x, item, is_lab, labels)
        loss.backward()
        r[multi] = (m, n, float(loss.detach()), x.grad)
    say(torch.equal(r[True][0].q, r[False][0].q), "nomulti: same soft pseudo-labels as the locked model")
    say(r[False][1] == K + 2 * (C - K) and r[True][1] > r[False][1] and np.isfinite(r[False][2]) and bool(torch.isfinite(r[False][3]).all()) and float(r[False][3].abs().sum()) > 0,
        f"nomulti: {r[False][1]} centres instead of {r[True][1]}, loss {r[True][2]:.3f} -> {r[False][2]:.3f}, finite gradient")

    kg = load(HERE / "kaggle_v12.py", "kaggle_v12")
    cmd = {j["run_name"]: mn.command(j) for js in mn.PACKS.values() for j in map(arm, js)}
    drop = lambda c, names: [v for i, v in enumerate(c) if not (v in names or (i and c[i - 1] in names))]
    free, bad = ("--run_name", "--seed"), []
    for k, (pack, runs) in kg.PLAN.items():
        for n in runs:
            c = cmd[n]
            t = n.split("_")[2] if "smoke" in n else n.split("_")[1]
            if c[c.index("--srd_weight") + 1] != "0.0":
                bad.append(n + ": SW-GCD on")
            if k == 0:
                continue
            if c[c.index("--seed") + 1] != n.split("_")[2][1:]:
                bad.append(n + ": wrong seed")
            if n.endswith("nomulti") and [x for x in drop(cmd[f"v9_{t}_s0_100ep_pt9_w30l"], free) if x != "--pe_multi"] != drop(c, free):
                bad.append(n + ": more than --pe_multi differs from the locked model")
            if n.endswith("simgcd_pt"):
                w = cmd[f"v9_{'air' if t == 'c100' else t}_s0_100ep_pt9_w30l"]
                if c[c.index("--pe_weight"):] != w[w.index("--pe_weight"):]:
                    bad.append(n + ": prototype settings differ from the locked model")
            if "simgcd" in n and (c[c.index("--memax_weight") + 1] if "--memax_weight" in c else "") != {"air": "1", "cars": "1", "cub": "2", "c100": "4"}[t]:
                bad.append(n + ": memax_weight is not the authors' value")
            if n.endswith("_simgcd") and any(x.startswith("--pe_") for x in c):
                bad.append(n + ": the baseline has the prototype loss")
            if n.endswith("selex") and ("--official_selex" not in c or c[2] != "sowf_a6000/train_selex_killtest.py" or c[c.index("--epochs") + 1] != ("20" if t == "c100" else "50")):
                bad.append(n + ": wrong SelEx command")
    say(not bad, "step-12 commands " + (str(bad) if bad else "as planned: locked settings everywhere, SelEx with its authors' settings, no SW-GCD, no PLDA in training"))
    t = (work / "sowf_a6000" / "train_simgcd_v8.py").read_text(encoding="utf-8")
    say("float(args.memax_weight) * me_max" in t and "2.0 * me_max" not in t, "SimGCD trainer reads --memax_weight")
    t = (work / "sowf_a6000" / "train_selex_killtest.py").read_text(encoding="utf-8")
    need = ("--official_selex", "OFFICIAL_SELEX_CONFIGS", "_build_cifar100_lt_datasets", "final_features.npz")
    say(all(x in t for x in need) and not (work / "sowf_a6000" / "train_selex_killtest.py").stat().st_size < 25000, "SelEx trainer (the version with the authors' settings) is in the worktree")
    print("ALL PASS" if ok else "SOMETHING FAILED: stop and report", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
