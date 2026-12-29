"""What does each part of the grouping (mng_group.py) add? No training, mng_group.py itself is not changed.

Build-up, one part more in every line:
  k-means      C centres on the split, no labels (the old way)
  +multi       Multi-Prototype and Tail-Aware: 5C micro prototypes, joined by links / links of the smaller side until C groups are left; no label is used
  +known       Pseudo Known/Novel, first half: the labelled images of every Known class are an anchor, two anchors never join, the cut counts free groups (= MNG-)
  +tail        Pseudo Known/Novel, second half: an anchor takes at most 1.5 x expected + 5 images (= MNG, the full method)
The parts have the names of mng_group.py. The first version of this script called the room of an anchor "Tail-Aware" by mistake: Tail-Aware is the ratio to the smaller side.
Take one out, the rest stays:
  -multi       C micro prototypes instead of 5C
  -known       no anchors; the room of an anchor has no meaning then, so this is the line +multi
  -room        no room (= +known)
  -shared      a link between two images counts 1 instead of the share of neighbours they have in common; the ratio stays
  -neighbours  the linked pair with the closest centres joins first; this takes out the share of common neighbours AND the ratio, only the mutual links stay
  -ratio       Tail-Aware out: the pair with the largest number of links joins first; the number is not divided by the links of the smaller side

Rules, fixed on 2026-12-26 before any number of this script was seen. For a part and a set: loss = full method minus the method without the part, All (class average), mean over runs.
  A part HELPS on a set when the loss is >= 1.0 on D_U, >= 0 on Test, and > 0 on D_U in every run. It HURTS when the loss is <= -1.0 on D_U or on Test. Otherwise NO CLEAR EFFECT.
  A part may be called necessary in the paper only when it helps on at least two of ImageNet-100-LT, CIFAR-100-LT (IR 100), Herbarium 19 and hurts on none of them.
  Whatever comes out is reported; mng_group.py stays locked.
  Added on 2026-12-26 11:10, after the first 60 runs: the way -shared. The first version had only -neighbours, which takes out two things at once (found by Tam's agent), so it could not
  say what the common neighbours alone do. Same rules for the new line, fixed before its numbers were seen.

  python -X utf8 ablate_mng.py --roots "D:\\gcd-hosts\\Ke_hoach_y_tuong_1_2" --out report_ablation          all sets, goes on where it stopped
  python -X utf8 ablate_mng.py ... --only slow --jobs 2                                                    only runs whose name contains the text
k-means and the search for neighbours run on the GPU when there is one (--device cpu switches it off), the joining always runs on the CPU. All ways of one run use the same device.
"""
import argparse
import csv
import heapq
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mng_group as g  # noqa: E402

FULL = {"in100": "ImageNet-100-LT (IR 213)", "c100ir100": "CIFAR-100-LT (IR 100)", "herb": "Herbarium 19 (IR 46)", "c100": "CIFAR-100-LT (IR 50)",
        "cars": "Cars (IR 10)", "air": "Aircraft (IR 10)", "cub": "CUB (IR 10)"}
HIGH = ("in100", "c100ir100", "herb")
BUILD = ("k-means", "+multi", "+known", "+tail")
OUT = {"Multi-Prototype": "-multi", "Tail-Aware (ratio to the smaller side)": "-ratio", "Pseudo Known/Novel (anchors and room)": "+multi", "room of the anchors alone": "+known", "share of common neighbours": "-shared", "links instead of centres": "-neighbours"}
WAYS = BUILD + ("-multi", "-ratio", "-shared", "-neighbours")
COLS = ["All", "Old", "New", "Few", "uFew", "N->K", "N->N'", "starved", "micro All"]
HOSTS = {"in100": ("BaCon slow", "SimGCD slow", "BaCon", "SimGCD"), "c100ir100": ("BaCon slow", "SimGCD slow", "BaCon", "SimGCD", "SelEx"), "herb": ("BaCon", "SimGCD", "BaCon, 200 epochs", "SimGCD, 200 epochs", "BaCon slow", "SimGCD slow"),
         "c100": ("BaCon",), "cars": ("BaCon", "SimGCD", "BaCon slow", "SimGCD slow"), "air": ("BaCon", "SimGCD", "BaCon slow", "SimGCD slow"), "cub": ("BaCon", "SimGCD", "BaCon slow", "SimGCD slow")}


def merge(w, size, total, k_known, n_free, m_min, n_lab, room, rule="ratio"):
    """g._merge with another choice of the next pair. rule "ratio" is the original and is not touched here."""
    if rule == "ratio":
        return g._merge(w, size, total, k_known, n_free, m_min, n_lab, room)
    m = len(size)
    size, total = size.astype(np.float64).copy(), total.copy()
    size0, total0 = size.copy(), total.copy()
    near = [dict() for _ in range(m)]
    for a in range(m):
        for q in range(w.indptr[a], w.indptr[a + 1]):
            b = int(w.indices[q])
            if b != a and w.data[q] > 0:
                near[a][b] = float(w.data[q])
    version, alive = np.zeros(m, np.int64), np.ones(m, bool)
    norm = np.linalg.norm(total, axis=1)
    if rule == "links":
        strength = lambda a, b: near[a][b]
    else:
        strength = lambda a, b: float(total[a] @ total[b] / max(norm[a] * norm[b], 1e-12))
    free = int((size[k_known:] >= m_min).sum())
    heap = [(-strength(a, b), a, b, 0, 0) for a in range(m) for b in near[a] if a < b and not b < k_known]
    heapq.heapify(heap)
    steps, count = [], [free]

    def join(a, b, push=True):
        nonlocal free
        if b < k_known or (a >= k_known and len(near[a]) < len(near[b])):
            a, b = b, a
        free -= sum(z >= k_known and size[z] >= m_min for z in (a, b))
        size[a] += size[b]
        total[a] += total[b]
        norm[a] = np.linalg.norm(total[a])
        alive[b] = False
        for z, v in near[b].items():
            if z != a:
                near[a][z] = near[a].get(z, 0.0) + v
                del near[z][b]
                near[z][a] = near[a][z]
        near[a].pop(b, None)
        near[b] = {}
        version[a] += 1
        version[b] += 1
        free += a >= k_known and size[a] >= m_min
        for z in near[a] if push else ():
            if not (a < k_known and z < k_known):
                i, j = min(a, z), max(a, z)
                heapq.heappush(heap, (-strength(a, z), i, j, version[i], version[j]))

    while heap:
        _, a, b, va, vb = heapq.heappop(heap)
        if not (alive[a] and alive[b]) or version[a] != va or version[b] != vb:
            continue
        if room is not None and a < k_known and size[a] + size[b] - n_lab[a] > room[a]:
            continue
        steps.append((a, b))
        join(a, b)
        count.append(free)
    while free > n_free:
        ids = np.where(alive & ((size >= m_min) | (np.arange(m) < k_known)))[0]
        c = g._l2(total[ids])
        s = c @ c.T
        np.fill_diagonal(s, -9)
        s[np.ix_(ids < k_known, ids < k_known)] = -9
        i, j = np.unravel_index(s.argmax(), s.shape)
        a, b = sorted((int(ids[i]), int(ids[j])))
        steps.append((a, b))
        join(a, b, push=False)
        count.append(free)
    count = np.array(count)
    enough = np.where(count >= n_free)[0]
    stop = int(enough[-1]) if len(enough) else int(np.where(count == count.max())[0][-1])
    size, total, parent, alive = size0, total0, np.arange(m), np.ones(m, bool)

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in steps[:stop]:
        a, b = root(a), root(b)
        if a == b:
            continue
        if b < k_known:
            a, b = b, a
        size[a] += size[b]
        total[a] += total[b]
        parent[b], alive[b] = a, False
    keep = np.where(alive & ((np.arange(m) < k_known) | (size >= m_min)))[0]
    return None, keep, total


def plain_links(idx, lab, m):
    """g._micro_links with weight 1 for every pair of mutual nearest neighbours."""
    n, k = idx.shape
    a = csr_matrix((np.ones(n * k), (np.repeat(np.arange(n), k), idx.ravel())), shape=(n, n))
    q = csr_matrix((np.ones(n), (np.arange(n), lab)), shape=(n, m))
    return (q.T @ a.multiply(a.T).tocsr() @ q).tocsr()


def group(xl, yl, x, k_known, c, micro, near, balanced, anchors=True, limit=True, rule="ratio", shared=True):
    """The steps of g.mng_groups with switches. near: the k nearest neighbours, over D_L and the split together, or over the split alone without anchors."""
    n = len(x)
    k = max(4, int(round(g.K_FACTOR * np.sqrt(n / c))))
    m_min = max(g.M_MIN, int(round(k / g.M_DIV)))
    micro = np.unique(micro, return_inverse=True)[1].reshape(-1)
    a = k_known if anchors else 0
    lab, xa = (np.concatenate([yl, a + micro]), np.vstack([xl, x])) if anchors else (micro, x)
    m = a + int(micro.max()) + 1
    w = (g._micro_links if shared else plain_links)(near[:, :k], lab, m)
    size, total = np.bincount(lab, minlength=m), np.zeros((m, x.shape[1]))
    np.add.at(total, lab, xa)
    n_lab = np.bincount(yl, minlength=k_known).astype(np.float64) if anchors else np.zeros(0)
    room = g.ROOM[0] * (np.full(a, n / c) if balanced else n_lab) + g.ROOM[1] if anchors and limit else None
    _, keep, total = merge(w, size, total, a, c - a, m_min, n_lab, room, rule)
    return (x @ g._l2(total[keep]).T).argmax(1).astype(np.int64)


def score_run(job):
    """All ways on both splits of one run, clustering seeds 0, 1, 2. Returns rows for the cache."""
    t, host, seed, name, path, work, threads, device, visible = job
    import torch
    torch.set_num_threads(threads)
    sys.path.insert(0, work)
    from report_v8 import score
    from score_mng import tiers
    from sowf_a6000 import eval_suite as ev, metrics
    if device != "cpu":  # report_v8 and score_mng hide the GPU when they are imported
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        if visible is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = visible
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("[STOP] this Python sees no GPU: use --device cpu, or a torch with CUDA")
    dev = str(ev._device())  # the one that k-means takes
    t0 = time.time()
    with np.load(path) as z:
        d = {n: z[n] for n in z.files if not n.startswith("logits")}
    yl, yu = d["y_lab"].astype(np.int64), d["y_du"].astype(np.int64)
    k, c = int(d["num_known"]), int(d["num_classes"])
    xl, counts = g._l2(d["x_lab"].astype(np.float32)), np.bincount(np.concatenate([yl, yu]), minlength=c)
    todo = [("D_U", d["x_du"], yu)]
    if "x_test" in d and not (d["x_test"].shape == d["x_du"].shape and np.array_equal(d["y_test"], d["y_du"])):
        todo.append(("Test", d["x_test"], d["y_test"].astype(np.int64)))
    rows = []
    for split, x, y in todo:
        x, bal = g._l2(x.astype(np.float32)), split == "Test"
        kk = max(4, int(round(g.K_FACTOR * np.sqrt(len(x) / c))))
        both, alone = g._nearest(np.vstack([xl, x]), kk, dev), g._nearest(x, kk, dev)
        got = {}
        for s in (0, 1, 2):
            one, five = ev.run_greedy_kmeans_gpu(x, c, seed=s), ev.run_greedy_kmeans_gpu(x, min(len(x), g.MICRO * c), seed=s)
            f = lambda micro=five, near=both, **q: group(xl, yl, x, k, c, micro, near, bal, **q)
            full = f()
            if s == 0:
                same = g.mng_groups(xl, yl, x, k, c, five, balanced=bal)["pred"]  # on the CPU, so the neighbours of both sides come from the CPU
                assert np.array_equal(full if dev == "cpu" else f(near=g._nearest(np.vstack([xl, x]), kk, "cpu")), same), f"{name} {split}: the switches do not give mng_group.py back"
            for w, p in {"k-means": one, "+multi": f(near=alone, anchors=False), "+known": f(limit=False), "+tail": full, "-multi": f(micro=one),
                         "-ratio": f(rule="links"), "-shared": f(shared=False), "-neighbours": f(rule="centres")}.items():
                p = np.asarray(p, np.int64)
                got.setdefault(w, []).append({**score(metrics, y, p, k, c, counts), **tiers(metrics, y, p, k, c, counts)})
        rows += [[t, host, seed, name, split, w] + [round(float(np.mean([v[q] for v in vs])), 3) for q in COLS] for w, vs in got.items()]
    print(f"[{(time.time() - t0) / 60:.1f} min, {dev}] {name}: " + ", ".join(f"{r[5]} {r[6]:.1f}" for r in rows if r[4] == "D_U"), flush=True)
    return rows


def table(rows, head):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(v) for v in r) + " |" for r in rows])


def report(rows, out):
    val = {(r[0], r[1], int(r[2]), r[4], r[5]): dict(zip(COLS, map(float, r[6:]))) for r in rows}
    pairs = [(t, h) for t in FULL for h in HOSTS[t] if any(q[:2] == (t, h) for q in val)]
    seeds = lambda t, h: sorted({q[2] for q in val if q[:2] == (t, h)})
    mean = lambda t, h, sp, w, q="All": (lambda v: float(np.mean(v)) if v else None)([val[t, h, s, sp, w][q] for s in seeds(t, h) if (t, h, s, sp, w) in val])
    f = lambda v, sg="": "-" if v is None else f"{v:{sg}.1f}"
    md = ["# What each part of the grouping adds", __doc__.split("Rules, fixed")[0].split("\n", 2)[2].strip(), "", "Class-average accuracy, mean over runs and 3 clustering seeds."]
    for sp in ("D_U", "Test"):
        ps = [p for p in pairs if mean(*p, sp, "+tail") is not None]
        md += [f"\n## Build-up, All, {sp}", table([[FULL[t], h, len(seeds(t, h))] + [f(mean(t, h, sp, w)) for w in BUILD] + [f(mean(t, h, sp, b) - mean(t, h, sp, a), "+") for a, b in zip(BUILD, BUILD[1:])] for t, h in ps],
                                                  ["set", "features of", "runs", "k-means", "+ Multi-Prototype and Tail-Aware", "+ Known anchors", "+ room of the anchors (full)", "gain Multi and Tail", "gain anchors", "gain room"])]
        md += [f"\n## Take one part out, All, {sp}: full method minus the method without the part",
               table([[FULL[t], h, len(seeds(t, h)), f(mean(t, h, sp, "+tail"))] + [f(mean(t, h, sp, "+tail") - mean(t, h, sp, w), "+") for w in OUT.values()] for t, h in ps], ["set", "features of", "runs", "full"] + list(OUT))]
    verdict, best = [], {}
    for part, w in OUT.items():
        line = [part]
        for t in FULL:
            hs = [h for tt, h in pairs if tt == t]
            if not hs:
                line.append("-")
                continue
            h = hs[0]  # the first host of HOSTS that is there = the one of the main table
            du = [val[t, h, s, "D_U", "+tail"]["All"] - val[t, h, s, "D_U", w]["All"] for s in seeds(t, h)]
            te = [val[t, h, s, "Test", "+tail"]["All"] - val[t, h, s, "Test", w]["All"] for s in seeds(t, h) if (t, h, s, "Test", w) in val]
            a, b = np.mean(du), np.mean(te) if te else 0.0
            best[part, t] = "HURTS" if a <= -1 or b <= -1 else "HELPS" if a >= 1 and b >= 0 and min(du) > 0 else "no clear effect"
            line.append(f"{best[part, t]} ({a:+.1f}" + (f" / {b:+.1f})" if te else ")"))
        v = [best.get((part, t)) for t in HIGH]
        line.append("not known yet" if None in v else "yes" if v.count("HELPS") >= 2 and "HURTS" not in v else "NO")
        verdict.append(line)
    md += ["\n## Verdict (rules in ablate_mng.py; host of the main table: " + ", ".join(f"{t} {next(h for tt, h in pairs if tt == t)}" for t in FULL if any(tt == t for tt, _ in pairs)) + "; in brackets the loss on D_U / Test)",
           table(verdict, ["part"] + list(FULL.values()) + ["may be called necessary"])]
    for sp in ("D_U", "Test"):  # which disease a part treats; shown only, in no rule
        md += [f"\n## What a part changes, {sp}: full method minus the method without the part (N->K, N->N', starved: below 0 is better; Few, uFew: above 0 is better)",
               table([[FULL[t], h, part] + [f(mean(t, h, sp, "+tail", q) - mean(t, h, sp, w, q), "+") for q in COLS] for t, h in pairs for part, w in OUT.items() if mean(t, h, sp, w) is not None],
                     ["set", "features of", "part"] + COLS)]
    for sp in ("D_U", "Test"):
        md += [f"\n## Errors and tail, {sp}", table([[FULL[t], h, w] + [f(mean(t, h, sp, w, q)) for q in COLS] for t, h in pairs for w in WAYS if mean(t, h, sp, w) is not None], ["set", "features of", "way"] + COLS)]
    text = "\n".join(md) + "\n"
    (out / "report_ablation.md").write_text(text, encoding="utf-8")
    print(text.split("\n## What a part changes")[0])


def compare(rows, cache):
    """The lines k-means, +known, +tail are RAW+KM, MNG-, MNG of score_mng.py: same seeds. Not equal to the last digit: k-means depends on
    rounding, so another machine or the GPU moves a run a little (up to 0.6 on one run between two machines, 0.1 on average)."""
    if not cache.is_file():
        return print(f"[CHECK] no {cache}, nothing to compare with")
    with open(cache, newline="", encoding="utf-8") as fh:
        old = {(r["run"], r["split"], r["scorer"]): r for r in csv.DictReader(fh)}
    same = {"k-means": "RAW+KM", "+known": "MNG-", "+tail": "MNG"}
    gap = [(abs(float(r[6 + COLS.index("All")]) - float(old[r[3], r[4], same[r[5]]]["All"])), r[3], r[4], r[5]) for r in rows if r[5] in same and (r[3], r[4], same[r[5]]) in old]
    print(f"[CHECK] {len(gap)} numbers also in {cache.name}, largest difference in All: " + (f"{max(gap)[0]:.3f} ({', '.join(max(gap)[1:])})" if gap else "-") + ("  LOOK AT THIS" if gap and max(gap)[0] > 1.0 else ""))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--roots", default=str(HERE.parent), help="folders to search, separated by ;")
    p.add_argument("--work", default=str(HERE / "worktree_v8"))
    p.add_argument("--out", default="report_ablation2")
    p.add_argument("--scores", default=str(HERE / "report_mng" / "scores_cache.csv"), help="numbers of score_mng.py to compare with")
    p.add_argument("--only", default="", help="only runs whose name contains the text")
    p.add_argument("--jobs", type=int, default=1, help="runs at the same time; every one gets cpu count / jobs threads")
    p.add_argument("--list", action="store_true")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    a = p.parse_args()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import score_mng
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    hit = score_mng.find([Path(r.strip()) for r in a.roots.split(";") if r.strip()], score_mng.registry())
    jobs = [(t, h, s, *v) for (t, h, s), v in hit.items() if v and t in HOSTS and h in HOSTS[t]]
    jobs.sort(key=lambda j: (j[0] == "herb", list(FULL).index(j[0]), HOSTS[j[0]].index(j[1]), j[2]))
    cf, rows = out / "ablation_scores.csv", []
    if cf.is_file():
        with open(cf, newline="", encoding="utf-8") as fh:
            rows = list(csv.reader(fh))[1:]
    todo = [j for j in jobs if j[3] not in {r[3] for r in rows} and a.only in j[3]]
    print(f"{len(jobs)} runs found, {len(todo)} to do: " + ", ".join(j[3] for j in todo), flush=True)
    if a.list:
        return
    threads = max(1, (os.cpu_count() or 4) // a.jobs)

    def add(new):
        rows.extend([[str(v) for v in r] for r in new])
        with open(cf, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows([["set", "features of", "seed", "run", "split", "way"] + COLS] + rows)
    work = [(*j[:4], str(j[4]), str(Path(a.work).resolve()), threads, a.device, visible) for j in todo]
    if a.jobs > 1:
        with mp.get_context("spawn").Pool(a.jobs) as pool:
            for r in pool.imap_unordered(score_run, work):
                add(r)
    else:
        for j in work:
            add(score_run(j))
    if rows:
        report(rows, out)
        compare(rows, Path(a.scores))


if __name__ == "__main__":
    main()
