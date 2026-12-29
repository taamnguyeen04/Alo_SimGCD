"""CPU checks of step 9 (v9) before any GPU time, about 2 minutes. D_U labels are read ONLY to print diagnostics.
  python 02_check_v9.py --work worktree_v8 --old ..\\v8f\\proto_evidence.py --old_modal ..\\v8f\\modal_v8.py
         --feats ..\\v8f\\runs_r8\\kaggle\\v8f_air_s0_100ep_bacon\\final_features.npz
Checks: (1) every step-8 mode is bit-identical to v8f (teacher, centres, loss, gradient); (2) pull=joint gives a gate in [0,1] and never
adds mass; (3) lab_w pulls labelled images and only them; (4) the projection option changes the centres, not the teacher;
(5) the trainer copy has the warmup and the new flags; (6) old packs and commands unchanged, new commands as planned.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(HERE / "worktree_v8"))
    ap.add_argument("--old", default=str(HERE.parent / "v8f" / "proto_evidence.py"))
    ap.add_argument("--old_modal", default=str(HERE.parent / "v8f" / "modal_v8.py"))
    ap.add_argument("--feats", required=True, help="final_features.npz of a finished BaCon run")
    a = ap.parse_args()
    work = Path(a.work).resolve()
    sys.path.insert(0, str(work))
    ok = True

    def say(cond, msg):
        nonlocal ok
        ok = ok and bool(cond)
        print(("[PASS] " if cond else "[FAIL] ") + msg, flush=True)

    new, old = load(work / "sowf_a6000" / "proto_evidence.py", "pe_new"), load(Path(a.old), "pe_old")
    z = np.load(a.feats)
    K, C = int(z["num_known"]), int(z["num_classes"])
    xl, yl, xu, yu, lu = z["x_lab"], z["y_lab"].astype(int), z["x_du"], z["y_du"].astype(int), z["logits_du"]
    torch.manual_seed(0)
    item = torch.cat([torch.randint(0, len(xl), (16,)), len(xl) + torch.randint(0, len(xu), (48,))])
    is_lab = item < len(xl)
    labels = torch.where(is_lab, torch.as_tensor(yl)[item.clamp(max=len(xl) - 1)], torch.full_like(item, 10 ** 6))  # D_U labels would crash if read
    zb = (torch.as_tensor(np.vstack([xl, xu]), dtype=torch.float32)[item] + 0.05 * torch.randn(64, xl.shape[1])).repeat(2, 1)

    def run(mod, zin=zb, ref=None, **kw):
        m = mod.ProtoEvidence(K, C, **kw)
        st = m.refresh(xl, yl, xu, seed=0, logits_du=lu, **(ref or {}))
        cen = m.centres.clone()
        x = zin.clone().requires_grad_(True)
        loss = m.loss(x, item, is_lab, labels)
        loss.backward()
        return types.SimpleNamespace(m=m, st=st, cen=cen, loss=float(loss), g=x.grad)

    def quality(m):
        """Diagnosis with D_U labels: share of the pull mass that goes to a prototype of the right class, Novel mass pulled to Known, Known mass kept."""
        q, grp = m.q.numpy().astype(float), m.sub_group.argmax(1).numpy()[m.member.numpy()]
        w = np.zeros((m.g, C))
        np.add.at(w, (grp, yu), 1)
        lab = np.concatenate([np.arange(K), K + w[K:, K:].argmax(1)])
        right = (lab[None] == yu[:, None])
        kn = yu < K
        return (q * right).sum() / q.sum(), q[~kn][:, :K].sum(1).mean(), (q * right)[kn].sum(1).mean(), q.sum(1).mean()

    modes = {"ood plda": dict(pull="ood"), "agree plda": dict(pull="agree"), "oodm_raw": dict(pull="ood", multi=True, space="raw"),
             "oodm_raw_ns2": dict(pull="ood", multi=True, space="raw", novel_slots=2.0), "allm_raw_ns2": dict(pull="all", multi=True, space="raw", novel_slots=2.0)}
    r = {}
    for k, kw in modes.items():
        n, o = run(new, **kw), run(old, **kw)
        r[k] = n
        say(torch.equal(n.m.q, o.m.q) and torch.equal(n.m.member, o.m.member) and torch.equal(n.cen, o.cen) and n.loss == o.loss and torch.equal(n.g, o.g),
            f"{k}: identical to v8f (loss {n.loss:.4f})")
    base = dict(multi=True, space="raw", novel_slots=2.0)
    r["w30l"], r["w30lj"] = run(new, pull="ood", lab_w=0.35, **base), run(new, pull="joint", lab_w=0.35, **base)
    rng = np.random.default_rng(0)
    pj = rng.standard_normal((xl.shape[1], 256)) / 16
    zp = zb @ torch.as_tensor(pj, dtype=torch.float32)
    r["w30ljp"] = run(new, zin=zp, ref=dict(x_lab_loss=xl @ pj, x_du_loss=xu @ pj), pull="joint", lab_w=0.35, **base)
    for k in ("w30l", "w30lj", "w30ljp"):
        say(np.isfinite(r[k].loss) and torch.isfinite(r[k].g).all(), f"{k}: finite loss {r[k].loss:.4f} and gradient {float(r[k].g.norm()):.4f}")
    q_all, q_j = r["allm_raw_ns2"].m.q, r["w30lj"].m.q
    gate = r["w30lj"].m._joint_gate(new._l2(xl.astype(np.float64)), yl, new._l2(xu.astype(np.float64)),
                                    r["w30lj"].m.sub_group.argmax(1).numpy()[r["w30lj"].m.member.numpy()], lu.astype(np.float64))
    say(gate.min() >= 0 and gate.max() <= 1 and bool((q_j <= q_all + 1e-6).all()), f"joint: gate in [0,1], mean {gate.mean():.3f}, only removes mass")
    kn = yu < K
    print(f"  joint gate, diagnosis with labels: mean on true Known {gate[kn].mean():.3f}, on true Novel {gate[~kn].mean():.3f}", flush=True)
    for k in ("oodm_raw_ns2", "allm_raw_ns2", "w30lj"):
        print("  {:13s} right share of the pull {:.3f} | Novel mass pulled to Known {:.3f} | Known mass on its own prototype {:.3f} | total mass {:.3f}".format(k, *quality(r[k].m)), flush=True)
    lab2 = is_lab.repeat(2)
    say(float(r["oodm_raw_ns2"].g[lab2].abs().max()) == 0 and float(r["w30l"].g[lab2].norm()) > 0 and torch.equal(r["w30l"].g[~lab2], r["oodm_raw_ns2"].g[~lab2]),
        "lab_w: gradient on labelled images only with lab_w > 0, unlabelled part unchanged")
    say(r["w30ljp"].cen.shape[1] == 256 and torch.equal(r["w30ljp"].m.q, q_j) and torch.equal(r["w30ljp"].m.member, r["w30lj"].m.member), "projection: 256-d centres, same teacher")

    t = (work / "sowf_a6000" / "train_bacon_v8.py").read_text(encoding="utf-8")
    need = ("--pe_start", "--pe_ramp", "--pe_lab", "--pe_on", "lab_w=args.pe_lab", "pe_on_now = use_pe and epoch >= args.pe_start", "if pe_on_now:", "cl_total = cl_total + pe_w * pe_loss",
            "logits_du=lu_f.astype(np.float16)")
    say(all(x in t for x in need), "trainer copy: warmup, ramp, labelled anchor, projection " + str([x for x in need if x not in t] or ""))
    ramp = [round(0.6 * min(1.0, (e - 30 + 1) / 10), 2) for e in (30, 34, 39, 40, 99)]
    print(f"  weight at epochs 30, 34, 39, 40, 99 (0-based): {ramp}", flush=True)

    class _NoModal(types.ModuleType):
        def __getattr__(self, name):
            return self

        def __call__(self, *x, **k):
            return x[0] if len(x) == 1 and callable(x[0]) and not k else self

    sys.modules["modal"] = _NoModal("modal")
    mo, mn = load(Path(a.old_modal), "modal_old"), load(HERE / "modal_v8.py", "modal_new")
    same = all(mo.PACKS[k] == mn.PACKS.get(k) and all(mo.command(j if "arm" in j else dict(j, arm="ood")) == mn.command(j if "arm" in j else dict(j, arm="ood"))
                                                      for j in mo.PACKS[k]) for k in mo.PACKS)
    say(same, f"modal_v8.py: the {len(mo.PACKS)} old packs and their commands are unchanged")
    kg = load(HERE / "kaggle_v9.py", "kaggle_v9")
    say(sorted(x for _, rs in kg.PLAN.values() for x in rs) == sorted(j["run_name"] for j in mn.PACKS["kaggle_v9"]), "kaggle_v9 plan = pack kaggle_v9")
    ref = {j["run_name"]: mn.command(j) for j in mn.PACKS["kaggle_nosw"]}
    bad = []
    for j in mn.PACKS["kaggle_v9"] + mn.PACKS["v9_start"]:
        c, n = mn.command(j), j["run_name"]
        val = lambda f: c[c.index(f) + 1] if f in c else None
        t_, s_, arm = n.split("_")[1], n.split("_")[2], n.split("pt9_")[1]
        b = ref[f"v8f_{t_}_{s_}_100ep_bacon"]
        strip = lambda x: [v for i, v in enumerate(x) if i == 0 or x[i - 1] != "--run_name"]
        if strip(c[: len(b)]) != strip(b):
            bad.append(n + ": host flags differ from the bacon run")
        want = {"--pe_start": arm[1:3], "--pe_lab": "0.35" if "l" in arm else None, "--pe_pull": "joint" if "j" in arm else "ood",
                "--pe_on": "proj" if arm.endswith("p") else None, "--pe_space": "raw", "--pe_novel_slots": "2", "--srd_weight": "0.0"}
        bad += [f"{n}: {f}={val(f)}, expected {w}" for f, w in want.items() if val(f) != w]
    say(not bad, "step-9 commands: BaCon host identical to the step-8 bacon run, no SW-GCD, no PLDA, flags as planned " + (str(bad) if bad else ""))
    print("ALL PASS" if ok else "SOMETHING FAILED: stop and report", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
