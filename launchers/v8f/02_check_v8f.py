"""CPU checks of step 8 (v8f) before any GPU time. A few minutes on the laptop. D_U labels are read ONLY to print diagnostics.
  python 02_check_v8f.py --work worktree_v8 --old ..\\v8e\\proto_evidence.py --old_modal ..\\v8e\\modal_v8.py
         --feats D:\\gcd-hosts\\research_redesign\\evidence\\modal_bacon_v2\\bacon_v2_air_s0_100ep_plain\\final_features.npz
Checks: (1) space=plda is bit-identical to v8e for ood and oodm; (2) space=raw (no PLDA) gives a finite loss and gradient for
all / ood / oodm; (3) multi log-mean-exp still exact in raw space; (4) the trainer copy has --pe_space; (5) the old packs and commands
of modal_v8.py are unchanged and the new packs hold what kaggle_v8f.py plans; (6) the raw arms really pass --pe_space raw and the
bacon arm has no SW-GCD and no prototype loss.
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
    ap.add_argument("--old", default=str(HERE.parent / "v8e" / "proto_evidence.py"))
    ap.add_argument("--old_modal", default=str(HERE.parent / "v8e" / "modal_v8.py"))
    ap.add_argument("--feats", required=True, help="final_features.npz of a finished BaCon run (Aircraft plain is best)")
    a = ap.parse_args()
    work = Path(a.work).resolve()
    sys.path.insert(0, str(work))
    ok = True

    def say(cond, msg):
        nonlocal ok
        ok = ok and bool(cond)
        print(("[PASS] " if cond else "[FAIL] ") + msg, flush=True)

    new = load(work / "sowf_a6000" / "proto_evidence.py", "pe_new")
    old = load(Path(a.old), "pe_old")
    z = np.load(a.feats)
    K, C = int(z["num_known"]), int(z["num_classes"])
    xl, yl, xu, yu, lu = z["x_lab"], z["y_lab"].astype(int), z["x_du"], z["y_du"].astype(int), z["logits_du"]
    torch.manual_seed(0)
    item = torch.cat([torch.randint(0, len(xl), (16,)), len(xl) + torch.randint(0, len(xu), (48,))])
    is_lab = item < len(xl)
    labels = torch.where(is_lab, torch.as_tensor(yl)[item.clamp(max=len(xl) - 1)], torch.zeros_like(item))
    zb = (torch.as_tensor(np.vstack([xl, xu]), dtype=torch.float32)[item] + 0.05 * torch.randn(64, xl.shape[1])).repeat(2, 1)
    got = {}
    runs = (("ood_v8e", old, dict(pull="ood")), ("ood_plda", new, dict(pull="ood")), ("oodm_v8e", old, dict(pull="ood", multi=True)),
            ("oodm_plda", new, dict(pull="ood", multi=True)), ("all_raw", new, dict(pull="all", space="raw")),
            ("ood_raw", new, dict(pull="ood", space="raw")), ("oodm_raw", new, dict(pull="ood", multi=True, space="raw")),
            ("oodm_raw_ns1", new, dict(pull="ood", multi=True, space="raw", novel_slots=1.0)),
            ("oodm_raw_ns2", new, dict(pull="ood", multi=True, space="raw", novel_slots=2.0)),
            ("allm_raw_ns2", new, dict(pull="all", multi=True, space="raw", novel_slots=2.0)))
    for tag, mod, kw in runs:
        m = mod.ProtoEvidence(K, C, **kw)
        st = m.refresh(xl, yl, xu, seed=0, logits_du=lu)
        x = zb.clone().requires_grad_(True)
        loss = m.loss(x, item, is_lab, labels)
        loss.backward()
        q = m.q.numpy()
        km = q[:, :K].sum(1)
        # diagnostics only (labels of D_U): mass kept on Known for true Known / true Novel images, and pseudo-group purity
        mem = m.member.numpy()
        grp = mem if not m.multi else m.sub_group.numpy().argmax(1)[mem]
        pur = np.mean([np.bincount(yu[grp == g]).max() / (grp == g).sum() for g in np.unique(grp)])
        got[tag] = (m, float(loss), (round(float(km[yu < K].mean()), 3), round(float(km[yu >= K].mean()), 3)))
        print(f"  {tag:10s} Known kept / Novel pulled {got[tag][2]}  group purity {pur:.3f}  pe loss {float(loss):.4f}  "
              f"grad {float(x.grad.norm()):.4f}  {st}", flush=True)
        say(np.isfinite(float(loss)) and torch.isfinite(x.grad).all() and np.isfinite(q).all(), f"{tag}: finite loss, gradient and q")
    for o, n in (("ood_v8e", "ood_plda"), ("oodm_v8e", "oodm_plda")):
        mo, mn = got[o][0], got[n][0]
        say(torch.equal(mo.q, mn.q) and torch.equal(mo.member, mn.member) and torch.equal(mo.centres, mn.centres) and got[o][1] == got[n][1],
            f"{n} identical to v8e")
    mo1, mn1 = got["oodm_raw"][0], got["oodm_raw_ns1"][0]
    say(torch.equal(mo1.q, mn1.q) and torch.equal(mo1.member, mn1.member) and torch.equal(mo1.centres, mn1.centres), "novel_slots 1 identical to the default")
    m2 = got["oodm_raw_ns2"][0]
    say(m2.g == K + 2 * (C - K) and m2.q.shape[1] == m2.g and m2.sub_group.shape[1] == m2.g and m2.g > C,
        f"novel_slots 2: {m2.g} prototypes during training (K={K}, C={C})")
    m = got["oodm_raw"][0]
    zn = torch.nn.functional.normalize(torch.randn(4, xl.shape[1]), dim=-1)
    lg = zn @ m.centres.T / m.tau
    G = m.sub_group.bool()
    slow = torch.stack([torch.stack([torch.logsumexp(lg[i][G[:, g]], 0) - float(np.log(int(G[:, g].sum()))) if G[:, g].any() else torch.tensor(-1e4)
                                     for g in range(C)]) for i in range(4)])
    top = lg.max(1, keepdim=True).values
    s = (torch.exp(lg - top) * m.sub_valid) @ m.sub_group
    fast = torch.where(m.sub_count > 0, torch.log(s / m.sub_count.clamp(min=1.0) + 1e-30) + top, torch.full_like(s, -1e4))
    say(float((slow - fast).abs().max()) < 1e-4, f"raw multi log-mean-exp (max diff {float((slow - fast).abs().max()):.1e}), {m.centres.shape[0]} sub-prototypes")
    t = (work / "sowf_a6000" / "train_bacon_v8.py").read_text(encoding="utf-8")
    say("--pe_space" in t and "space=args.pe_space" in t, "trainer copy has --pe_space")
    say("--pe_novel_slots" in t and "novel_slots=args.pe_novel_slots" in t, "trainer copy has --pe_novel_slots")

    class _NoModal(types.ModuleType):
        def __getattr__(self, name):
            return self

        def __call__(self, *x, **k):
            return x[0] if len(x) == 1 and callable(x[0]) and not k else self

    sys.modules["modal"] = _NoModal("modal")
    mo, mn = load(Path(a.old_modal), "modal_old"), load(HERE / "modal_v8.py", "modal_new")
    common = [k for k in mo.PACKS if k in mn.PACKS]
    same = all(mo.command(j if "arm" in j else dict(j, arm=p)) == mn.command(j if "arm" in j else dict(j, arm=p))
               for k in common for j in mo.PACKS[k] for p in ("all", "ood"))
    say(same and all(mo.PACKS[k] == mn.PACKS[k] for k in common), f"modal_v8.py: old packs and commands unchanged ({len(common)} packs compared)")
    kg = load(HERE / "kaggle_v8f.py", "kaggle_v8f")
    plan = [r for k, (_, rs) in kg.PLAN.items() if k > 0 for r in rs]
    say(sorted(plan) == sorted(j["run_name"] for j in mn.PACKS["kaggle_nosw"]), f"kaggle_v8f plan = pack kaggle_nosw ({len(plan)} runs)")
    bad = []
    for j in mn.PACKS["kaggle_nosw"] + mn.PACKS["kaggle_nosw_smoke"]:
        c = mn.command(j)
        if c[c.index("--srd_weight") + 1] != "0.0":
            bad.append(j["run_name"] + " has SW-GCD")
        raw = "_raw" in j["run_name"]
        if raw != ("--pe_space" in c and c[c.index("--pe_space") + 1] == "raw"):
            bad.append(j["run_name"] + " space flag")
        ns2 = j["run_name"].endswith("_ns2")
        if ns2 != ("--pe_novel_slots" in c and c[c.index("--pe_novel_slots") + 1] == "2"):
            bad.append(j["run_name"] + " novel slots flag")
        if j["run_name"].endswith("_bacon") and "--pe_weight" in c:
            bad.append(j["run_name"] + " has a prototype loss")
    say(not bad, "step-8 commands: srd 0 everywhere, --pe_space raw exactly on *_raw, --pe_novel_slots 2 exactly on *_ns2, no prototype loss on bacon "
        + (str(bad) if bad else ""))
    print("ALL PASS" if ok else "SOMETHING FAILED: stop and report", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
