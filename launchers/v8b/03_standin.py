"""CPU stand-in for training: two small residual adapters on saved CLS features, BaCon-style losses + SW-GCD relation loss,
with and without the real ProtoTail v8 loss (the same proto_evidence.py that goes into the trainer).
It is NOT real training. It only decides whether GPU money is worth spending, and with which --pull.
  python -u 03_standin.py --work worktree_v8 --sets ep0_air=<npz> ep0_cars=<npz> sw_s0=<npz> ... --seeds 0,1,2,3,4 --jobs 2 --out standin_v8b
Finished runs are kept, so the same command continues after an interruption. Labels of D_U and Test are used for scoring only.
"""
import argparse
import copy
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ARMS = ("base", "ood", "all", "novel")
SHOW = ("All", "Old", "New", "uFew", "N->K", "N->N'", "share N->K", "share N->N'", "starved")


class Adapter(nn.Module):
    def __init__(self, d, h=256):
        super().__init__()
        self.a, self.b = nn.Linear(d, h), nn.Linear(h, d)
        nn.init.zeros_(self.b.weight)
        nn.init.zeros_(self.b.bias)

    def forward(self, x):
        return F.normalize(x + self.b(F.gelu(self.a(5.0 * x))), dim=-1)


def softcon(z, m, t=0.07):
    b = len(z)
    f = torch.cat([z[:, 0], z[:, 1]])
    s = f @ f.T / t
    s = s - s.max(1, keepdim=True)[0].detach()
    e = 1.0 - torch.eye(2 * b)
    m = m.repeat(2, 2) * e
    lp = s - torch.log((s.exp() * e).sum(1, keepdim=True) + 1e-9)
    return -((m * lp).sum(1) / m.sum(1).clamp_min(1e-9)).mean()


def relation(zs, zt, ts=0.15, tt=0.10):
    a, b = zs.chunk(2)
    c, d = zt.chunk(2)
    return -0.5 * sum((F.softmax(u @ v.T / tt, -1) * F.log_softmax(x @ y.T / ts, -1)).sum(1).mean() for x, y, u, v in ((a, b, c, d), (b, a, d, c)))


def train(pev, d, arm, seed, epochs=30, every=10, lr=1e-3, sw=0.35, w_rel=0.6, w_pe=0.6):
    torch.manual_seed(seed)
    k, c, dim = int(d["num_known"]), int(d["num_classes"]), d["x_lab"].shape[1]
    ten = lambda v: F.normalize(torch.as_tensor(np.asarray(v), dtype=torch.float32), dim=-1)
    xl, xu, yl = ten(d["x_lab"]), ten(d["x_du"]), torch.as_tensor(d["y_lab"].astype(np.int64))
    nl, nu = len(xl), len(xu)
    ce, cl, head = Adapter(dim), Adapter(dim), nn.Parameter(F.normalize(torch.randn(c, dim), dim=-1))
    proj = nn.Sequential(nn.Linear(dim, 512), nn.GELU(), nn.Linear(512, 128))
    opt = torch.optim.AdamW([*ce.parameters(), *cl.parameters(), head, *proj.parameters()], lr=lr, weight_decay=1e-4)
    n = torch.bincount(yl, minlength=k).float()
    mu = torch.zeros(k, dim).index_add_(0, yl, xl) / n.clamp_min(1)[:, None]
    ok = n[yl] > 1
    res = ((xl - mu[yl]) * torch.sqrt(n[yl] / (n[yl] - 1).clamp_min(1))[:, None])[ok]
    view = lambda x: F.normalize(x + 0.5 * res[torch.randint(len(res), (len(x),))], dim=-1)
    pe = None if arm == "base" else pev.ProtoEvidence(k, c, pull=arm)
    is_lab, log = torch.cat([torch.ones(128), torch.zeros(128)]).bool(), []
    for ep in range(epochs):
        if ep % every == 0:
            ref = copy.deepcopy(cl).eval()
            with torch.no_grad():
                gl, gu = cl(xl).double().numpy(), cl(xu).double().numpy()
            f = pev.PLDA(gl, d["y_lab"].astype(np.int64), np.vstack([gl, gu]))
            t = torch.as_tensor(f.w * f.g ** -0.2 * np.sqrt(np.maximum(0.0, 1.0 - 1.0 / f.g)), dtype=torch.float32)
            m0 = torch.as_tensor(f.mu, dtype=torch.float32)
            if pe is not None:
                log.append({"epoch": ep, **pe.refresh(gl, d["y_lab"], gu, seed=seed)})
        for _ in range(min((nl + nu) // 256, 25)):
            i, j = torch.randint(nl, (128,)), torch.randint(nu, (128,))
            x, y = torch.cat([xl[i], xu[j]]), yl[i]
            x2 = torch.cat([view(x), view(x)])
            fce, fcl = ce(x2), cl(x2)
            a, b = (fce @ F.normalize(head, dim=-1).T).chunk(2)
            sup_ce = 0.5 * (F.cross_entropy(a[:128] / 0.1, y) + F.cross_entropy(b[:128] / 0.1, y))
            tt = 0.07 - 0.03 * min(ep / 15, 1)
            dist = -0.5 * ((F.softmax(a.detach() / tt, -1) * F.log_softmax(b / 0.1, -1)).sum(1).mean() + (F.softmax(b.detach() / tt, -1) * F.log_softmax(a / 0.1, -1)).sum(1).mean())
            mp = F.softmax(torch.cat([a, b]) / 0.1, -1).mean(0)
            loss = (1 - sw) * (dist + (mp * torch.log(mp + 1e-9)).sum()) + sw * sup_ce
            z = torch.stack(F.normalize(proj(fcl), dim=-1).chunk(2), 1)
            sup = softcon(z[:128], (y[:, None] == y[None]).float())
            loss = loss + (1 - sw) * softcon(z, torch.eye(256), 1.0)
            if ep < 1:
                loss = loss + sw * sup
            else:
                p = 0.5 * (F.softmax(a.detach() / 0.1, -1) + F.softmax(b.detach() / 0.1, -1))
                m = p @ p.T
                m.fill_diagonal_(1.0)
                loss = loss + 0.5 * sw * (sup + softcon(z, m))
            with torch.no_grad():
                zt = F.normalize((ref(x2) - m0) @ t, dim=-1)
            loss = loss + w_rel * (relation(fce, zt) + relation(fcl, zt))
            if pe is not None:
                loss = loss + w_pe * pe.loss(fcl, torch.cat([i, nl + j]), is_lab, torch.cat([y, torch.full((128,), -1)]))
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        out = {q: cl(ten(d[q])).numpy() for q in ("x_lab", "x_du", "x_test")}
    return {**{q: d[q] for q in ("y_lab", "y_du", "y_test", "num_known", "num_classes")}, **out}, log


def work_one(a, name, path, arm, seed):
    sys.path[:0] = [str(Path(a.work).resolve()), str(HERE)]
    import report_v8
    from sowf_a6000 import ebward_plugin, eval_suite, metrics, proto_evidence
    with np.load(path) as z:
        d = {q: z[q] for q in z.files}
    t0 = time.time()
    feats, log = train(proto_evidence, d, arm, seed, epochs=a.epochs)
    s = report_v8.score_feats((eval_suite, ebward_plugin, metrics), feats, [seed])
    f = Path(a.out).resolve() / f"{name}_{seed}_{arm}.json"
    f.write_text(json.dumps({"set": name, "seed": seed, "arm": arm, "sec": round(time.time() - t0), "log": log, "scores": s}), encoding="utf-8")


def summary(out, sets):
    v, rows = {}, []
    for f in sorted(out.glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        for split, scorer, s in r["scores"]:
            v[r["set"], r["seed"], r["arm"], split, scorer] = s
            rows.append({"set": r["set"], "seed": r["seed"], "arm": r["arm"], "split": split, "scorer": scorer, **{q: round(x, 2) for q, x in s.items()}})
    with open(out / "standin_scores.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    groups = {"ep0": [n for n in sets if n.startswith("ep0")], "trained": [n for n in sets if n.startswith("sw")], "new": [n for n in sets if n.startswith("new")], **{n: [n] for n in sets if n.startswith("ep0")}}
    head = ["start", "arm", "split", "scorer", "pairs"] + list(SHOW)
    md = ["# Stand-in v8b: arm minus base", "Mean difference, and how many pairs went up. For N->K, N->N' and starved, lower is better. Shares are percent of all errors.", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for g, names in groups.items():
        for arm in ARMS[1:]:
            for split in ("Test", "D_U"):
                for scorer in ("RAW+CW", "PLDA+CW"):
                    ks = [q for q in v if q[0] in names and q[2:] == (arm, split, scorer) and (q[0], q[1], "base", split, scorer) in v]
                    if ks:
                        ds = {m: [v[q][m] - v[q[0], q[1], "base", split, scorer][m] for q in ks] for m in SHOW}
                        md.append("| " + " | ".join([g, arm, split, scorer, str(len(ks))] + [f"{np.mean(x):+.1f} ({sum(t > 0 for t in x)}/{len(x)})" for x in ds.values()]) + " |")
    def mean(g, m, split="Test", scorer="RAW+CW", arm="ood"):
        x = [v[q][m] - v[q[0], q[1], "base", split, scorer][m] for q in v if q[0] in groups[g] and q[2:] == (arm, split, scorer) and (q[0], q[1], "base", split, scorer) in v]
        return (float(np.mean(x)), sum(t > 0 for t in x), len(x)) if x else (float("nan"), 0, 0)

    md += ["", "## Rule fixed before the run"]
    for arm in ARMS[1:]:
        t = lambda *u, **w: mean(*u, arm=arm, **w)
        a1, a2 = t("ep0", "All"), t("ep0", "All", split="D_U")
        rule = {
            "1 ep0 RAW+CW All >= +1.0 and 7/10 up, Test and D_U": min(a1[0], a2[0]) >= 1.0 and min(a1[1], a2[1]) >= 7,
            "2 ep0 RAW+CW N->K falls, Test and D_U": max(t("ep0", "N->K")[0], t("ep0", "N->K", split="D_U")[0]) < 0,
            "3 ep0 PLDA+CW Test All >= -0.5": t("ep0", "All", scorer="PLDA+CW")[0] >= -0.5}
        for i, g in ((4, "trained"), (5, "new")):
            rule[f"{i} {g} RAW+CW: Test All >= -0.5, D_U All >= 0, Test N->K <= +1.0, Test New >= -1.0"] = (
                t(g, "All")[0] >= -0.5 and t(g, "All", split="D_U")[0] >= 0 and t(g, "N->K")[0] <= 1.0 and t(g, "New")[0] >= -1.0)
        md += [f"- **{arm}**: " + ("PASS" if all(rule.values()) else "FAIL")] + [f"  - {'ok' if x else 'NO'}: {n}" for n, x in rule.items()]
    text = "\n".join(md) + "\n"
    (out / "standin_v8b.md").write_text(text, encoding="utf-8")
    print(text)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", required=True)
    p.add_argument("--sets", nargs="+", required=True, help="name=path. Names start with ep0, sw or new")
    p.add_argument("--seeds", default="0,1,2,3,4", help="for ep0 sets")
    p.add_argument("--seeds_trained", default="0,1,2", help="for trained sets (sw..., new...)")
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--out", default="standin_v8b")
    p.add_argument("--one", default="")
    a = p.parse_args()
    sets = dict(s.split("=", 1) for s in a.sets)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if a.one:
        name, seed, arm = a.one.split(",")
        return work_one(a, name, sets[name], arm, int(seed))
    for n, f in sets.items():
        assert n.startswith(("ep0", "sw", "new")) and Path(f).is_file(), f"bad set: {n}={f}"
    seeds = [int(s) for s in a.seeds.split(",")]
    late = [int(s) for s in a.seeds_trained.split(",")]
    todo = [(n, s, arm) for arm in a.arms.split(",") for n in sets for s in (seeds if n.startswith("ep0") else late) if not (out / f"{n}_{s}_{arm}.json").is_file()]
    live, failed = [], 0
    print(f"{len(todo)} runs to do", flush=True)
    while todo or live:
        while todo and len(live) < a.jobs:
            t = todo.pop(0)
            cmd = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--work", a.work, "--out", str(out), "--epochs", str(a.epochs), "--one", ",".join(map(str, t)), "--sets"] + a.sets
            live.append((t, time.time(), subprocess.Popen(cmd)))
        time.sleep(1)
        for q in [q for q in live if q[2].poll() is not None]:
            live.remove(q)
            failed += q[2].returncode != 0
            print("DONE" if q[2].returncode == 0 else "FAILED", q[0], f"{time.time() - q[1]:.0f}s, {len(todo) + len(live)} left", flush=True)
    summary(out, sets)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
