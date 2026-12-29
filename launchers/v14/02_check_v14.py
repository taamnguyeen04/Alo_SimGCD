"""CPU checks of step 14 (v14) before any GPU time, about 1 minute.
  python 02_check_v14.py --work worktree_v8 --old_dir ..\\v13
(1) the old way of making groups (--pe_group ward) gives exactly the loss of step 13; (2) old packs and commands are unchanged; (3) the new commands differ from
plain BaCon, and from pt9_w30l, only where planned; (4) both trainers know --pe_group; (5) the new grouping finds the classes of a small long-tailed toy set and
never sees a label of D_U; (6) in the loss there are exactly C groups and the number of prototypes follows the size of a group; (7) the split files are there; (8) a checkpoint of --ckpt_every gives back the same state, a half-written
one is not used, and modal_v14.py runs the commands of kaggle_v14.py plus --ckpt_every.
"""
import argparse
import importlib.util
import os
import sys
import types
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np  # noqa: E402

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


def toy(seed=0, known=8, novel=8, dim=48):
    """Classes of 300 to 6 images, half of the Known images labelled."""
    rng = np.random.default_rng(seed)
    c = known + novel
    size = np.concatenate([np.geomspace(300, 12, known), np.geomspace(300, 6, novel)]).astype(int)
    mu = rng.normal(size=(c, dim))
    mu /= np.linalg.norm(mu, axis=1, keepdims=True)
    y = np.repeat(np.arange(c), size)
    x = mu[y] + 0.09 * rng.normal(size=(len(y), dim))
    lab = np.zeros(len(y), bool)
    for k in range(known):
        i = np.where(y == k)[0]
        lab[i[: len(i) // 2]] = True
    return x[lab].astype(np.float32), y[lab], x[~lab].astype(np.float32), y[~lab], known, c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(HERE / "worktree_v8"))
    ap.add_argument("--old_dir", default=str(HERE.parent / "v13"))
    a = ap.parse_args()
    work, old, ok = Path(a.work).resolve(), Path(a.old_dir).resolve(), True

    def say(cond, msg):
        nonlocal ok
        ok = ok and bool(cond)
        print(("[PASS] " if cond else "[FAIL] ") + msg, flush=True)

    norm = lambda p: Path(p).read_bytes().replace(b"\r\n", b"\n")
    say(all(norm(work / "sowf_a6000" / f) == norm(HERE / f) for f in ("proto_evidence.py", "mng_group.py")), "the worktree holds this folder's proto_evidence.py and mng_group.py")

    # 1, 5, 6: the loss and the grouping
    sys.path.insert(0, str(work))
    import torch
    new = load(work / "sowf_a6000" / "proto_evidence.py", "pe_new")
    prev = load(old / "proto_evidence.py", "pe_old")
    xl, yl, xu, yu, k, c = toy()
    kw = dict(dims=32, tau=0.1, pull="ood", multi=True, space="raw", lab_w=0.35)
    gap = []
    for slots, free in ((2.0, 0), (2.0, 3), (1.0, 0)):
        pes = [m.ProtoEvidence(k, c, novel_slots=slots, free=free, **kw) for m in (prev, new)]
        st = [p.refresh(xl, yl, xu, seed=0) for p in pes]
        item = torch.as_tensor(np.random.default_rng(1).choice(len(xl) + len(xu), 64, replace=False))
        lab = item < len(xl)
        y = torch.where(lab, torch.as_tensor(yl)[item.clamp(max=len(xl) - 1)], torch.full_like(item, -1))
        z = torch.as_tensor(np.vstack([xl, xu]))[item].repeat(2, 1)
        v = [float(p.loss(z.clone(), item, lab, y)) for p in pes]
        gap.append(abs(v[0] - v[1]) + float((pes[0].q - pes[1].q).abs().max()) + (st[0] != st[1]))
    say(max(gap) == 0, f"--pe_group ward: teacher, log and loss identical to step 13 (largest difference {max(gap)})")
    pe = new.ProtoEvidence(k, c, novel_slots=1.0, group="mng", **kw)
    st = pe.refresh(xl, yl, xu, seed=0)
    from sowf_a6000 import metrics
    p = pe.q.argmax(1).numpy()
    member = pe.sub_group.argmax(1).numpy()[pe.member.numpy()]
    subs = np.bincount(pe.sub_group.argmax(1).numpy()[: pe.lab_offset], minlength=c)
    size = np.bincount(member, minlength=c)
    acc = metrics.evaluate_predictions(yu, member, c, k, np.bincount(np.concatenate([yl, yu]), minlength=c))["macro_all"]
    say(acc >= 97 and pe.g == c and len(np.unique(member)) == c, f"new groups on the toy set: {len(np.unique(member))} groups for {c} classes, class-average accuracy {acc:.1f}% (smallest class 6 images, largest 300)")
    say(np.all(subs == np.maximum(1, np.round(2 * c * size / len(xu)))), f"prototypes per group follow its size: {subs.tolist()} for sizes {size.tolist()}")
    say(np.all((p == member) | (pe.q.sum(1).numpy() < 1)) and st["group"] == "mng", f"teacher built, log: groups {st['groups']}, largest {st['largest']}, open_mass {st['open_mass']}")

    # 2, 3: commands
    sys.modules["modal"] = _NoModal("modal")
    mo, mn = load(old / "modal_v8.py", "modal_old"), load(HERE / "modal_v8.py", "modal_new")
    arm = lambda j: j if "arm" in j else dict(j, arm="ood")
    say(all(mo.PACKS[q] == mn.PACKS.get(q) and all(mo.command(arm(j)) == mn.command(arm(j)) for j in mo.PACKS[q]) for q in mo.PACKS), f"the {len(mo.PACKS)} old packs and their commands are unchanged")
    kg = load(HERE / "kaggle_v14.py", "kaggle_v14")
    cmd = {j["run_name"]: mn.command(j) for js in mn.PACKS.values() for j in map(arm, js)}

    def opts(x):
        o = {}
        for i, w in enumerate(x):
            if w.startswith("--"):
                o[w] = x[i + 1] if i + 1 < len(x) and not x[i + 1].startswith("--") else True
        return {q: v for q, v in o.items() if q not in ("--run_name", "--seed", "--out_root", "--eval_epochs", "--dump_milestone_npz")}

    differ = lambda x, y: {q: (y.get(q), x.get(q)) for q in set(x) | set(y) if x.get(q) != y.get(q)}
    lock = opts(cmd["v10_c100_s0_100ep_pt9_w30l"])
    bad, n = [], 0
    for q, (pack, runs) in kg.PLAN.items():
        for r in runs if pack == "kaggle_v14" else []:
            n += 1
            _, t, s, ep, kind = r.split("_")
            base = opts(cmd[{"in100": f"v13_in100_{s}_100ep_bacon", "herb": f"v13_herb_{s}_50ep_bacon", "c100ir100": f"v10_c100_{s}_100ep_bacon"}.get(t, f"v8f_{t}_{s}_100ep_bacon")])
            if t == "c100ir100":
                base["--imb_ratio"] = "100"  # the plain BaCon command of step 10, with imbalance 100 instead of 50
            d = differ(opts(cmd[r]), base)
            pe_ = {x: v[1] for x, v in d.items() if x.startswith("--pe_")}
            rest = {x: v[1] for x, v in d.items() if not x.startswith("--pe_")}
            start = "0" if kind.startswith("pt14e") else "20" if t == "herb" else "30"
            want = {"--bb_lr_scale": "0.1"} if kind in ("slow", "pt14es", "pt14ers") else {}
            if kind in ("pt14r", "pt14er", "pt14ers"):
                want["--soft_until"] = start  # BaCon's own pseudo-label loss stops when ours starts
            if rest != want:
                bad.append(f"{r}: differs from plain BaCon in {rest}")
            want = {x: v for x, v in lock.items() if x.startswith("--pe_")}
            want.update({"--pe_group": "mng", "--pe_novel_slots": "1", "--pe_start": start})
            if t == "herb":
                want["--pe_ramp"] = "5"
            if pe_ != ({} if kind in ("slow", "bacon") else want):
                bad.append(f"{r}: prototype settings {pe_}")
            if cmd[r][cmd[r].index("--seed") + 1] != s[1:]:
                bad.append(f"{r}: wrong seed")
    say(not bad, f"{n} step-14 commands " + (str(bad) if bad else "as planned: plain BaCon + the loss of pt9_w30l with the new groups; r = BaCon's own pseudo-label loss off from the start of ours; s, slow = backbone learning rate x 0.1"))

    old_cmd, bad, n = {j["run_name"]: mo.command(arm(j)) for js in mo.PACKS.values() for j in js}, [], 0
    for q, (pack, runs) in kg.PLAN.items():
        for r in runs if pack in ("kaggle_v12_sim", "kaggle_v14_base") else []:
            n += 1
            if pack == "kaggle_v12_sim":
                bad += [] if cmd[r] == old_cmd[r] else [f"{r}: not the command of step 12"]
                continue
            _, t, s, ep, kind = r.split("_")
            d = differ(opts(cmd[r]), opts(old_cmd[f"v13_in100_{s}_100ep_simgcd" if t == "in100" else f"v12_c100_{s}_20ep_selex" if kind == "selex" else f"v12_c100_{s}_100ep_simgcd"]))
            want = {**({"--imb_ratio": "100"} if t == "c100ir100" else {}), **({"--bb_lr_scale": "0.1"} if kind == "simgcdslow" else {})}
            bad += [] if {x: v[1] for x, v in d.items()} == want and cmd[r][cmd[r].index("--seed") + 1] == s[1:] else [f"{r}: {d}"]
            bad += ["prototype loss in " + r] if "--pe_weight" in cmd[r] else []
    say(not bad, f"{n} plain SimGCD and SelEx commands " + (str(bad) if bad else "are those of steps 12 and 13; only CIFAR-100-LT has imbalance 100, and simgcdslow the backbone learning rate x 0.1"))

    # 4, 7
    t, b = ((work / "sowf_a6000" / f).read_text(encoding="utf-8") for f in ("train_simgcd_v8.py", "train_bacon_v8.py"))
    say(all("--pe_group" in x and "group=args.pe_group" in x and "--bb_lr_scale" in x for x in (t, b)) and "epoch >= int(args.soft_until)" in b, "both trainers know --pe_group and --bb_lr_scale, the BaCon one --soft_until")
    lost = [str(work / "splits" / "imagenet100" / f) for f in kg.SPLIT_FILES if not (work / "splits" / "imagenet100" / f).is_file()]
    lost += [f"split of {q}" for q, ds in kg.SPLIT_DIRS.items() if not any((work / "data_uq_idxs_bacon" / d).is_dir() for d in ds)]
    lost += [] if (work / "data" / "ssb_splits" / "herbarium_19_class_splits.pkl").is_file() else ["Herbarium class split"]
    say(not lost, "split files of the six sets (CIFAR-100-LT at imbalance 50 and 100)" + (f" MISSING: {lost}" if lost else ""))

    # 8
    sys.modules["modal_v8"], sys.modules["kaggle_v14"] = mn, kg
    mm = load(HERE / "modal_v14.py", "modal_v14_check")
    js = mm.jobs_of("1,2,3,4,5,6,7,8,9,12,13,14,15,16,17,18,19,20")
    cut = lambda c: [x for i, x in enumerate(c) if x != "--out_root" and c[i - 1] != "--out_root"]
    say(all(cut(j["cmd"]) == cut(cmd[j["run_name"]]) + ["--ckpt_every", "5"] for j in js), f"modal_v14.py: {len(js)} commands are those of kaggle_v14.py plus --ckpt_every 5")
    sys.modules.pop("modal")  # the stand-in confuses torch
    import tempfile
    import torch
    rc = load(work / "sowf_a6000" / "resume_ckpt.py", "resume_ckpt_v14")
    a = types.SimpleNamespace(run_name="x", epochs=10)
    net = lambda: (lambda n: (n, torch.optim.SGD(n.parameters(), lr=0.1, momentum=0.9)))(torch.nn.Linear(4, 3))
    def step(n, o):
        o.zero_grad()
        n(torch.randn(8, 4)).pow(2).sum().backward()
        o.step()
    with tempfile.TemporaryDirectory() as td:
        n1, o1 = net()
        for e in (1, 2):
            step(n1, o1)
            rc.save_last(td, a, e, {"n": n1}, {"o": o1}, {"e": e}, [None])
        step(n1, o1)
        n2, o2 = net()
        e2, _ = rc.load_state(rc.find_last(td), a, {"n": n2}, {"o": o2})
        step(n2, o2)
        good = e2 == 2 and torch.equal(n1.weight, n2.weight)
        f = Path(td) / "last.pt"
        f.write_bytes(f.read_bytes()[:500])
        good = good and rc.find_last(td).endswith("prev.pt") and all("--ckpt_every" in x and "find_last(out_dir)" in x for x in (t, b))
    say(good, "--ckpt_every: going on from last.pt gives the same weights as not stopping, and a half-written last.pt is not used")
    print("ALL PASS" if ok else "SOMETHING FAILED: stop and report", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
