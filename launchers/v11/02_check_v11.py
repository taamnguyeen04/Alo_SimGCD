"""CPU checks of step 11 (v11) before any GPU time, about 2 minutes. D_U labels are read ONLY to print diagnostics.
  python 02_check_v11.py --work worktree_v8 --old ..\\v10\\proto_evidence.py --old_modal ..\\v10\\modal_v8.py
         --feats ..\\v9\\runs_r9\\kaggle\\v9_air_s0_100ep_pt9_w30l\\final_features.npz
Checks: (1) every step-10 mode is bit-identical to v10 (teacher, centres, loss, gradient); (2) free=5: same teacher, only Novel-Novel pairs leave the
denominator, images held at a Known prototype and labelled images keep their loss; (3) the other new arms change what they should; (4) both
trainer copies have the options; (5) old packs and commands unchanged, new commands as planned.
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
    ap.add_argument("--old", default=str(HERE.parent / "v10" / "proto_evidence.py"))
    ap.add_argument("--old_modal", default=str(HERE.parent / "v10" / "modal_v8.py"))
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
             "w30l": dict(pull="ood", lab_w=0.35, **base), "w30lj": dict(pull="joint", lab_w=0.35, **base), "rank": dict(pull="rank", lab_w=0.35, **base)}
    r = {}
    for k, kw in modes.items():
        n, o = run(new, **kw), run(old, **kw)
        r[k] = n
        say(torch.equal(n.m.q, o.m.q) and torch.equal(n.m.member, o.m.member) and torch.equal(n.cen, o.cen) and n.loss == o.loss and torch.equal(n.g, o.g),
            f"{k}: identical to v10 (loss {n.loss:.4f})")
    rng = np.random.default_rng(0)
    pj = rng.standard_normal((xl.shape[1], 256)) / 16
    zp = zb @ torch.as_tensor(pj, dtype=torch.float32)
    ref = dict(x_lab_loss=xl @ pj, x_du_loss=xu @ pj)
    n, o = (run(m, zin=zp, ref=ref, pull="joint", lab_w=0.35, **base) for m in (new, old))
    say(n.loss == o.loss and torch.equal(n.g, o.g) and torch.equal(n.cen, o.cen), f"w30ljp: identical to v10 (loss {n.loss:.4f})")

    # (2) Novel prototypes that are left alone
    f5 = run(new, pull="ood", lab_w=0.35, free=5, **base)
    m0, m5 = r["w30l"].m, f5.m
    sk = m5.skip
    live = np.unique(m5.sub_group.argmax(1).numpy()[m5.member.numpy()])
    say(torch.equal(m5.q, m0.q) and torch.equal(f5.cen, r["w30l"].cen) and not bool(sk[:K].any()) and not bool(sk[:, :K].any()) and not bool(sk.diagonal().any())
        and sorted(set(sk.sum(1).tolist())) in ([0, 5], [5]) and int((sk.sum(1) == 5).sum()) == int((live >= K).sum()),
        f"free: same teacher, {int(sk.any(1).sum())} Novel prototypes ignore 5 Novel neighbours each, Known never ignored (mean cosine {f5.st['free_sim']})")
    u, rows = ~is_lab, item[~is_lab] - len(xl)
    kn_row, z1 = m5.q[rows].argmax(1) < K, zb[:64][u]
    zn = torch.nn.functional.normalize(z1, dim=-1)
    m0.centres, m5.centres = r["w30l"].cen.clone(), r["w30l"].cen.clone()
    a0 = -(m0.q[rows] * m0._logp(zn)).sum(1)
    s5 = sk[m5.q[rows].argmax(1)]
    a5 = -(m5.q[rows].masked_fill(s5, 0.0) * m5._logp(zn, s5).masked_fill(s5, 0.0)).sum(1)
    say(torch.equal(a0[kn_row], a5[kn_row]) and bool((a5 <= a0 + 1e-5).all()) and bool((a5[~kn_row] < a0[~kn_row]).any()) and np.isfinite(f5.loss) and bool(torch.isfinite(f5.g).all()),
        f"free: loss of Known-side images unchanged, of Novel-side images lower or equal (mean {float(a0[~kn_row].mean()):.3f} -> {float(a5[~kn_row].mean()):.3f}), finite gradient")
    lab2 = is_lab.repeat(2)
    say(torch.equal(f5.g[lab2], r["w30l"].g[lab2]), "free: labelled images keep their gradient")

    # (3) the other arms
    l15, ns1 = run(new, pull="ood", lab_w=0.15, **base), run(new, pull="ood", lab_w=0.35, multi=True, space="raw", novel_slots=1.0)
    say(torch.equal(l15.m.q, m0.q) and torch.equal(l15.g[~lab2], r["w30l"].g[~lab2]) and torch.allclose(l15.g[lab2] * 0.35 / 0.15, r["w30l"].g[lab2], rtol=1e-3, atol=1e-7),
        "lab15: only the anchor changes, by 0.15 / 0.35")
    say(ns1.m.g == C and m0.g == K + 2 * (C - K), f"ns1: {ns1.m.g} prototypes instead of {m0.g}")
    say(bool((r["all"].m.q[:, :K] >= m0.q[:, :K] - 1e-6).all()) and torch.equal(r["all"].m.q[:, K:], m0.q[:, K:]), "nogate: the Known side is not reduced by the OOD weight, Novel side the same")
    for k, x in (("w30l", r["w30l"]), ("nogate", r["all"]), ("ns1", ns1)):
        print("  {:6s} right share of the pull {:.3f} | Novel mass pulled to Known {:.3f} | Known mass on its own prototype {:.3f} | total mass {:.3f}".format(k, *quality(x.m)), flush=True)

    t = (work / "sowf_a6000" / "train_bacon_v8.py").read_text(encoding="utf-8")
    need = ("--pe_start", "--pe_lab", "--pe_free", "free=args.pe_free", "pe2 = pe.with_centres(", "if pe_on_now:")
    say(all(x in t for x in need), "BaCon trainer copy has the new option " + str([x for x in need if x not in t] or ""))
    t = (work / "sowf_a6000" / "train_simgcd_v8.py").read_text(encoding="utf-8")
    need = ("--pe_start", "--pe_free", "_WithItem(train_dataset) if use_pe else train_dataset", "pe.refresh(xl_p, yl_p, xu_p", "loss = loss + pe_w * pe_loss", "pe.loss(s_cls, item_idx")
    say(all(x in t for x in need), "SimGCD trainer copy has the prototype loss " + str([x for x in need if x not in t] or ""))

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
    kg = load(HERE / "kaggle_v11.py", "kaggle_v11")
    packs = mn.PACKS["kaggle_v11"] + mn.PACKS["kaggle_v11_c100"] + mn.PACKS["kaggle_v11_sim"] + mn.PACKS["kaggle_v11_confirm"]
    say(sorted(x for _, rs in kg.PLAN.values() for x in rs) == sorted(j["run_name"] for j in packs), "kaggle_v11 plan = its four packs")
    old = {j["run_name"]: mn.command(j) for j in mn.PACKS["kaggle_v9"] + mn.PACKS["kaggle_v10_c100"]}
    drop = lambda x, names: [v_ for i, v_ in enumerate(x) if not (v_ in names or (i and x[i - 1] in names))]
    one = {"pt11_free": {"--pe_free": "5"}, "pt11_lab15": {"--pe_lab": "0.15"}, "pt11_ns1": {"--pe_novel_slots": "1"}, "pt11_nogate": {"--pe_pull": "all"},
           "pt11_freelab": {"--pe_free": "5", "--pe_lab": "0.15"}, "pt11_w03": {"--pe_weight": "0.3"}}
    bad = []
    for j in packs:
        c, n = mn.command(j), j["run_name"]
        val = lambda f: c[c.index(f) + 1] if f in c else None
        _, t_, s_, _, arm = n.split("_", 4)
        if float(val("--srd_weight")) != 0.0 or val("--seed") != s_[1:]:
            bad.append(n + ": SW-GCD on or wrong seed")
        ref_ = old["v10_c100_s0_100ep_pt9_w30l" if t_ == "c100" else f"v9_{t_}_s0_100ep_pt9_w30l"]
        if arm in one:
            free = ("--run_name", "--seed", *one[arm])
            if drop(c, free) != drop(ref_, free) or any(val(f) != w_ for f, w_ in one[arm].items()):
                bad.append(f"{n}: differs from pt9_w30l in more than {list(one[arm])}")
        else:
            pe = [x for x in c if x.startswith("--pe_") or x == "--dump_milestone_npz"]
            if c[2] != "sowf_a6000/train_simgcd_v8.py" or (arm == "simgcd") != (not pe):
                bad.append(n + ": wrong SimGCD command")
            if arm == "simgcd_pt" and c[c.index("--pe_weight"):] != ref_[ref_.index("--pe_weight"):]:
                bad.append(n + ": prototype settings differ from the BaCon host")
    say(not bad, "step-11 commands: only the planned change from pt9_w30l each, SimGCD host with the same prototype settings, no SW-GCD, no PLDA " + (str(bad) if bad else ""))
    print("ALL PASS" if ok else "SOMETHING FAILED: stop and report", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
