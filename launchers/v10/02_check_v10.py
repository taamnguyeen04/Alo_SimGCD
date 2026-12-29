"""CPU checks of step 10 (v10) before any GPU time, about 2 minutes. D_U labels are read ONLY to print diagnostics.
  python 02_check_v10.py --work worktree_v8 --old ..\\v9\\proto_evidence.py --old_modal ..\\v9\\modal_v8.py
         --feats ..\\v9\\runs_r9\\kaggle\\v9_air_s0_100ep_pt9_w30l\\final_features.npz
Checks: (1) every step-9 mode is bit-identical to v9 (teacher, centres, loss, gradient); (2) pull=rank only removes Known mass, never touches the
Novel side, reads no D_U label, and its mean stays at the planned level; (3) --pe_on both: same teacher in two spaces, both parts have a
gradient; (4) the trainer copy has the new options; (5) old packs and commands unchanged, new commands as planned.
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
    ap.add_argument("--old", default=str(HERE.parent / "v9" / "proto_evidence.py"))
    ap.add_argument("--old_modal", default=str(HERE.parent / "v9" / "modal_v8.py"))
    ap.add_argument("--feats", required=True, help="final_features.npz of a finished run with logits_du")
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

    base = dict(multi=True, space="raw", novel_slots=2.0)
    modes = {"ood plda": dict(pull="ood"), "agree plda": dict(pull="agree"), "ns2": dict(pull="ood", **base), "all": dict(pull="all", lab_w=0.35, **base),
             "w30l": dict(pull="ood", lab_w=0.35, **base), "w30lj": dict(pull="joint", lab_w=0.35, **base)}
    r = {}
    for k, kw in modes.items():
        n, o = run(new, **kw), run(old, **kw)
        r[k] = n
        say(torch.equal(n.m.q, o.m.q) and torch.equal(n.m.member, o.m.member) and torch.equal(n.cen, o.cen) and n.loss == o.loss and torch.equal(n.g, o.g),
            f"{k}: identical to v9 (loss {n.loss:.4f})")
    rng = np.random.default_rng(0)
    pj = rng.standard_normal((xl.shape[1], 256)) / 16
    zp = zb @ torch.as_tensor(pj, dtype=torch.float32)
    ref = dict(x_lab_loss=xl @ pj, x_du_loss=xu @ pj)
    n, o = (run(m, zin=zp, ref=ref, pull="joint", lab_w=0.35, **base) for m in (new, old))
    say(n.loss == o.loss and torch.equal(n.g, o.g) and torch.equal(n.cen, o.cen), f"w30ljp: identical to v9 (loss {n.loss:.4f})")

    # (2) the gate by rank
    r["rank"] = run(new, pull="rank", lab_w=0.35, **base)
    q_all, q_r = r["all"].m.q, r["rank"].m.q
    grp = r["rank"].m.sub_group.argmax(1).numpy()[r["rank"].m.member.numpy()]
    rho = float((grp < K).mean())
    say(bool((q_r[:, :K] <= q_all[:, :K] + 1e-6).all()) and torch.equal(q_r[:, K:], q_all[:, K:]), "rank: only removes Known mass, Novel side untouched")
    ka = q_all[:, :K].sum(1)
    w = (q_r[:, :K].sum(1) / ka.clamp(min=1e-12))[ka > 1e-3].numpy()
    v = r["rank"].m._joint_score(new._l2(xl.astype(np.float64)), yl, new._l2(xu.astype(np.float64)), grp, lu.astype(np.float64))
    rk = (np.argsort(np.argsort(v, kind="stable"), kind="stable") + 0.5) / len(v)
    gate = 1 / (1 + np.exp(-(rk - (1 - 0.7 * rho)) / 0.05))
    say(w.min() >= 0 and w.max() <= 1 + 1e-6 and abs(gate.mean() - 0.7 * rho) < 0.02, f"rank: gate in [0,1], mean {gate.mean():.3f} = 0.7 x {rho:.3f} (share of D_U in Known groups)")
    kn = yu < K
    print(f"  rank gate, diagnosis with labels: mean on true Known {gate[kn].mean():.3f}, on true Novel {gate[~kn].mean():.3f}", flush=True)
    for k in ("all", "w30l", "w30lj", "rank"):
        print("  {:6s} right share of the pull {:.3f} | Novel mass pulled to Known {:.3f} | Known mass on its own prototype {:.3f} | total mass {:.3f}".format(k, *quality(r[k].m)), flush=True)

    # (3) the loss in two places
    a_ = run(new, pull="ood", lab_w=0.35, **base)
    m2 = a_.m.with_centres(ref["x_lab_loss"], ref["x_du_loss"], yl)
    say(torch.equal(m2.q, a_.m.q) and m2.member is a_.m.member and m2.centres.shape == (len(a_.m.sub_group), 256) and a_.m.centres.shape[1] == xl.shape[1],
        "both: same teacher, CLS centres and 256-d centres side by side")
    c0, c1 = a_.m.centres.clone(), m2.centres.clone()
    x = zb.clone().requires_grad_(True)
    P = torch.as_tensor(pj, dtype=torch.float32)
    l1, l2 = a_.m.loss(x, item, is_lab, labels), m2.loss(x @ P, item, is_lab, labels)
    g1, g2 = (torch.autograd.grad(v_, x, retain_graph=True)[0] for v_ in (l1, l2))
    say(all(np.isfinite(float(v_)) for v_ in (l1, l2)) and float(g1.norm()) > 0 and float(g2.norm()) > 0 and not torch.equal(c0, a_.m.centres) and not torch.equal(c1, m2.centres),
        f"both: two finite losses ({float(l1):.3f}, {float(l2):.3f}) with a gradient, and each space updates its own centres")

    t = (work / "sowf_a6000" / "train_bacon_v8.py").read_text(encoding="utf-8")
    need = ("--pe_start", "--pe_lab", '"joint", "rank"]', '"proj", "both"]', "nonlocal pe2", "pe2 = pe.with_centres(", "0.5 * pe.loss(cl_cls, pe_item", "0.5 * pe2.loss(pe_in, pe_item", "if pe_on_now:")
    say(all(x in t for x in need), "trainer copy: gate by rank, loss in two places " + str([x for x in need if x not in t] or ""))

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
    kg = load(HERE / "kaggle_v10.py", "kaggle_v10")
    packs = mn.PACKS["kaggle_v10"] + mn.PACKS["kaggle_v10_c100"] + mn.PACKS["kaggle_v10_confirm"]
    say(sorted(x for _, rs in kg.PLAN.values() for x in rs) == sorted(j["run_name"] for j in packs), "kaggle_v10 plan = packs kaggle_v10, kaggle_v10_c100 and kaggle_v10_confirm")
    ref9 = {j["run_name"]: mn.command(j) for j in mn.PACKS["kaggle_v9"] + mn.PACKS["kaggle_nosw"]}
    drop = lambda x, names: [v_ for i, v_ in enumerate(x) if not (v_ in names or (i and x[i - 1] in names))]
    bad = []
    for j in packs:
        c, n = mn.command(j), j["run_name"]
        val = lambda f: c[c.index(f) + 1] if f in c else None
        _, t_, s_, _, arm = n.split("_", 4)
        if t_ != "c100":  # everything except the one new option must equal the pt9_w30l command of step 9
            free = ("--run_name", "--seed", "--pe_pull", "--pe_on")
            r9 = f"v8f_{t_}_s0_100ep_bacon" if arm == "bacon" else f"v9_{t_}_s0_100ep_pt9_w30l"
            if drop(c, free) != drop(ref9[r9], free) or val("--seed") != s_[1:]:
                bad.append(f"{n}: differs from {r9} in more than the new option and the seed")
        want = {"--srd_weight": "0.0", "--pe_pull": {"bacon": None, "pt10_rank": "rank"}.get(arm, "ood"), "--pe_on": "both" if arm == "pt10_both" else None,
                "--pe_lab": None if arm == "bacon" else "0.35", "--pe_start": None if arm == "bacon" else "30", "--pe_space": None if arm == "bacon" else "raw",
                "--dataset": {"air": "aircraft", "c100": "cifar100"}.get(t_, val("--dataset"))}
        bad += [f"{n}: {f}={val(f)}, expected {w_}" for f, w_ in want.items() if val(f) != w_]
    say(not bad, "step-10 commands: one change from pt9_w30l each, no SW-GCD, no PLDA, flags as planned " + (str(bad) if bad else ""))
    print("ALL PASS" if ok else "SOMETHING FAILED: stop and report", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
