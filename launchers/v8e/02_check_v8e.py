"""Step 7 CPU check (laptop, no GPU, about one minute). Run it from the v8e folder after 01_make_worktree.py:
  python 02_check_v8e.py --work worktree_v8 --old ..\\v8d\\proto_evidence.py --feats D:\\gcd-hosts\\research_redesign\\evidence\\modal_bacon_v2\\bacon_v2_air_s0_100ep_swgcd_a0\\final_features.npz
Checks, on the real Aircraft features of SW-GCD seed 0:
  1. v8e with pull ood / all gives exactly what v8d gives (q, groups, centres, loss).
  2. pull agree keeps the Known mass of Known images and cuts it for Novel images (labels used only here, to check).
     Expected on this file: ood 0.232 / 0.044, all 0.836 / 0.357, agree 0.683 / 0.196 (Known kept / Novel pulled to Known).
  3. multi: the group score equals a slow log-mean-exp over the sub-prototypes; loss and gradient are finite.
  4. The trainer copy has the new flags, and modal_v8.py gives the old packs the same commands as v8d.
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
    ap.add_argument("--old", default=str(HERE.parent / "v8d" / "proto_evidence.py"))
    ap.add_argument("--old_modal", default=str(HERE.parent / "v8d" / "modal_v8.py"))
    ap.add_argument("--feats", required=True)
    a = ap.parse_args()
    work = Path(a.work).resolve()
    sys.path.insert(0, str(work))
    ok = True

    def say(cond, msg):
        nonlocal ok
        ok &= bool(cond)
        print(("PASS " if cond else "FAIL ") + msg, flush=True)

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
    for tag, mod, kw in (("ood_old", old, dict(pull="ood")), ("ood_new", new, dict(pull="ood")), ("all_old", old, dict(pull="all")),
                         ("all_new", new, dict(pull="all")), ("agree", new, dict(pull="agree")), ("oodm", new, dict(pull="ood", multi=True)),
                         ("agreem", new, dict(pull="agree", multi=True))):
        m = mod.ProtoEvidence(K, C, **kw)
        st = m.refresh(xl, yl, xu, seed=0, **({} if mod is old else {"logits_du": lu}))
        x = zb.clone().requires_grad_(True)
        loss = m.loss(x, item, is_lab, labels)
        loss.backward()
        km = m.q.numpy()[:, :K].sum(1)
        got[tag] = (m, float(loss), (round(float(km[yu < K].mean()), 3), round(float(km[yu >= K].mean()), 3)))
        print(f"  {tag:8s} Known kept / Novel pulled {got[tag][2]}  pe loss {float(loss):.4f}  grad {float(x.grad.norm()):.4f}  {st}", flush=True)
        say(np.isfinite(float(loss)) and torch.isfinite(x.grad).all(), f"{tag}: finite loss and gradient")
    for o, n in (("ood_old", "ood_new"), ("all_old", "all_new")):
        mo, mn = got[o][0], got[n][0]
        say(torch.equal(mo.q, mn.q) and torch.equal(mo.member, mn.member) and torch.equal(mo.centres, mn.centres) and got[o][1] == got[n][1],
            f"{n} identical to v8d")
    say(got["agree"][2][0] > got["ood_new"][2][0] and got["agree"][2][1] < got["all_new"][2][1], f"agree between ood and all: {got['agree'][2]}")
    m = got["oodm"][0]
    zn = torch.nn.functional.normalize(torch.randn(4, xl.shape[1]), dim=-1)
    lg = zn @ m.centres.T / m.tau
    G = m.sub_group.bool()
    slow = torch.stack([torch.stack([torch.logsumexp(lg[i][G[:, g]], 0) - float(np.log(int(G[:, g].sum()))) if G[:, g].any() else torch.tensor(-1e4)
                                     for g in range(C)]) for i in range(4)])
    top = lg.max(1, keepdim=True).values
    s = (torch.exp(lg - top) * m.sub_valid) @ m.sub_group
    fast = torch.where(m.sub_count > 0, torch.log(s / m.sub_count.clamp(min=1.0) + 1e-30) + top, torch.full_like(s, -1e4))
    say(float((slow - fast).abs().max()) < 1e-4, f"multi log-mean-exp (max diff {float((slow - fast).abs().max()):.1e}), {m.centres.shape[0]} sub-prototypes")
    t = (work / "sowf_a6000" / "train_bacon_v8.py").read_text(encoding="utf-8")
    say(all(k in t for k in ("logits_du=lu0", "logits_du=lu_e", "--pe_multi", '"agree"')), "trainer copy has agree, multi and the head logits")

    class _NoModal(types.ModuleType):
        def __getattr__(self, name):
            return self

        def __call__(self, *x, **k):
            return x[0] if len(x) == 1 and callable(x[0]) and not k else self

    sys.modules["modal"] = _NoModal("modal")
    mo, mn = load(Path(a.old_modal), "modal_old"), load(HERE / "modal_v8.py", "modal_new")
    same = all(mo.command(j if "arm" in j else dict(j, arm=p)) == mn.command(j if "arm" in j else dict(j, arm=p))
               for jobs in mo.PACKS.values() for j in jobs for p in ("all", "ood"))
    common = [k for k in mo.PACKS if k in mn.PACKS]
    say(same and all(mo.PACKS[k] == mn.PACKS[k] for k in common), f"modal_v8.py: old packs and commands unchanged ({len(common)} packs compared)")
    print("ALL PASS" if ok else "SOMETHING FAILED: stop and report", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
