"""Chia Known / Novel bang mot diem OOD TRUOC, roi dua tung phia vao cac module ProtoTail DA TRAIN. Khong train, khong dung MNG.
Nhan cua D_U va Test chi dung de cham diem va cho hang 'oracle' (chia dung 100%).

Dau vao: file npz cua extract_head.py (co cls_*, part_*) hoac file cu chi co x_* (khi do chi chay duoc cac diem tinh tu dac trung).

DIEM OOD (cao = giong Known). z la logit chi tren K lop Known, chia nhiet do 0,1 nhu luc train; p = softmax(z).
  tu dac trung CLS  centre (diem cu), 1nn (diem cu), Maha, RelMaha, ViM, margin (SSKM: tam Known gan nhat tru tam Novel gan nhat)
  tu softmax        MSP, MaxLogit, Energy, Shannon, GEN (gamma 0,1), KL; moi diem tinh tren 4 nguon logit:
                      ncm   cos toi tam lop Known (khong can head)
                      cls   dau phan lop cua ProtoTail (nhanh hoc bang nhan that + pseudo-label)
                      part  kho prototype theo phan, da nhan cong Tail-Aware
                      fuse  cls + 0,5 part, dung cong thuc luc train
  mass:<nguon>      log tong xac suat Known tru log tong xac suat Novel, tren du C lop (chi co voi cls, part, fuse)
NGUONG
  count  so anh sang phia Known dung bang ti le cua giao thuc (D_U: bang so anh co nhan; Test: N K / C). Co gia dinh ve kich thuoc
  gmm    hop hai phan bo Gauss tren diem cua D_U, cat o cho hai ben bang nhau; dung chung nguong do cho Test. Khong gia dinh kich thuoc
SAU KHI CHIA
  head   phia Known lay lop Known co diem fuse cao nhat, phia Novel lay lop Novel co diem fuse cao nhat (Prototype + Pseudo + Tail-Aware da train)
  km     phia Known: k-means ban giam sat voi K tam; phia Novel: k-means voi C - K tam
  band   nhu km, nhung 20% anh nam sat nguong nhat khong bi ep phia nao, duoc chon trong ca C tam
MOC SO SANH (khong chia): kmeans = cach cham cua ProtoTail goc, SSKM, head = argmax fuse tren du C lop.

  python cham_ood_truoc.py --work <worktree_v8> --v14 <thu muc co report_v8.py> --out ket_qua ten=file.npz ...
"""
import argparse
import csv
import os
import sys
import time

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "4")
import numpy as np
import torch

T, LAM, GAMMA, BAND = 0.1, 0.5, 0.1, 0.20
SOFT = ("MSP", "MaxLogit", "Energy", "Shannon", "GEN", "KL")
GROUP = ("centre", "1nn", "Maha", "ViM", "margin", "GEN:ncm", "KL:ncm", "GEN:fuse", "GEN:cls", "KL:fuse", "Energy:fuse", "mass:fuse", "mass:cls")   # cac diem duoc chay km va band


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def lse(z):
    m = z.max(1, keepdims=True)
    return (m + np.log(np.exp(z - m).sum(1, keepdims=True)))[:, 0]


def softmax(z):
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def auroc(s, k):
    from scipy.stats import rankdata
    a, b = k.sum(), (~k).sum()
    return 100 * (rankdata(s)[k].sum() - a * (a + 1) / 2) / (a * b)


def gen(p, gamma=GAMMA, top=100):
    """Bai GEN, bang 1: - tong cua p^g (1 - p)^g tren M lop lon nhat, M = 100. O day K = 50 hoac 80 < 100 nen lay het."""
    q = -np.sort(-p, axis=1)[:, :top]
    return -((q * (1 - q)).clip(0) ** gamma).sum(1)


class Scores:
    """Moi thu duoc uoc luong tren D_L. Rieng margin can them dac trung (khong nhan) cua chinh tap dang cham."""

    def __init__(self, d, ev, seed):
        self.ev, self.seed, self.d = ev, seed, d
        xl, yl, K = d["x_lab"], d["y_lab"], d["K"]
        n = np.bincount(yl, minlength=K)
        assert n.min() > 0, "co lop Known khong co anh nao co nhan"
        s = np.zeros((K, xl.shape[1]))
        np.add.at(s, yl, xl)
        self.mu, self.cen = s / n[:, None], unit(s)
        r, g = xl - self.mu[yl], xl.mean(0, keepdims=True)
        inv = lambda q: np.linalg.inv(0.9 * q + 0.1 * np.trace(q) / len(q) * np.eye(len(q)))
        self.P, self.P0, self.g = inv(r.T @ r / len(xl)), inv((xl - g).T @ (xl - g) / len(xl)), g
        self.N = np.linalg.eigh(xl.T @ xl / len(xl))[1][:, :-128]
        z = xl @ self.cen.T / T
        self.alpha = z.max(1).mean() / np.linalg.norm(xl @ self.N, axis=1).mean()
        self.tpl = {}
        for src, zl in self.logits("lab").items():
            p = softmax(zl[:, :K])
            self.tpl[src] = np.log(np.stack([p[yl == c].mean(0) for c in range(K)]) + 1e-30)

    def logits(self, s):
        out = {"ncm": self.d["x_" + s] @ self.cen.T / T}
        if "cls_lab" in self.d:
            c, p = self.d["cls_" + s], self.d["part_" + s]
            out.update(cls=c / T, part=p / T, fuse=(c + LAM * p) / T)
        return out

    def __call__(self, s):
        x, K, C = self.d["x_" + s], self.d["K"], self.d["C"]

        def maha(m, P):
            a = x @ P
            return -((a * x).sum(1)[:, None] - 2 * a @ m.T + ((m @ P) * m).sum(1)[None]).min(1)
        g = x @ self.cen.T
        m1 = maha(self.mu, self.P)
        o = {"centre": g.max(1), "1nn": np.concatenate([(x[i:i + 4096] @ self.d["x_lab"].T).max(1) for i in range(0, len(x), 4096)]),
             "Maha": m1, "RelMaha": m1 - maha(self.g, self.P0), "ViM": lse(g / T) - self.alpha * np.linalg.norm(x @ self.N, axis=1)}
        p = self.ev.run_sskm_gpu(x.astype(np.float32), self.d["x_lab"].astype(np.float32), self.d["y_lab"], C, K, seed=self.seed).astype(int)
        q = np.zeros((C, x.shape[1]))
        np.add.at(q, np.concatenate([self.d["y_lab"], p]), np.vstack([self.d["x_lab"], x]))
        h, used = x @ unit(q).T, np.bincount(p, minlength=C)[K:] > 0
        o["margin"], self.sskm = h[:, :K].max(1) - h[:, K:][:, used].max(1), p
        for src, z in self.logits(s).items():
            zk = z[:, :K]
            pk = softmax(zk)
            lp = np.log(pk + 1e-30)
            o.update({f"MSP:{src}": pk.max(1), f"MaxLogit:{src}": zk.max(1), f"Energy:{src}": lse(zk), f"Shannon:{src}": (pk * lp).sum(1),
                      f"GEN:{src}": gen(pk), f"KL:{src}": -((pk * lp).sum(1)[:, None] - pk @ self.tpl[src].T).min(1)})
            if z.shape[1] > K:
                o["mass:" + src] = lse(zk) - lse(z[:, K:])
        return o


def gmm_cut(s):
    """Nguong khong can biet so luong: hai Gauss tren diem cua D_U, diem cat nam giua hai trung binh."""
    from sklearn.mixture import GaussianMixture
    lo, hi = np.quantile(s, [0.005, 0.995])
    v = s.clip(lo, hi)
    m, sd = v.mean(), v.std() + 1e-12
    g = GaussianMixture(2, random_state=0, n_init=3).fit(((v - m) / sd)[:, None])
    a, b = np.sort(g.means_[:, 0])
    t = np.linspace(a, b, 2001)
    return float(t[np.abs(g.predict_proba(t[:, None])[:, 0] - 0.5).argmin()] * sd + m)


def joint_km(x, xl, yl, K, C, allow_k, allow_n, seed, iters=100):
    """k-means ban giam sat voi C tam; moi anh chi duoc chon tam o (cac) phia cho phep. Anh co nhan giu dung lop cua no."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t = lambda v: torch.as_tensor(v, dtype=torch.float32, device=dev)
    x, xl, y = t(x), t(xl), torch.as_tensor(yl, device=dev)
    ak, an = torch.as_tensor(allow_k, device=dev), torch.as_tensor(allow_n, device=dev)
    rng = np.random.default_rng(seed)
    base = torch.zeros(C, x.shape[1], device=dev).index_add_(0, y, xl)
    cen = torch.nn.functional.normalize(base, dim=1)
    pool = x[an & ~ak] if int((an & ~ak).sum()) >= C - K else x[an]
    best = torch.full((len(pool),), 4.0, device=dev)                      # k-means++ co chon thu, giong run_greedy_kmeans_gpu
    if len(pool) < C - K:
        return None
    for j in range(K, C):
        w = best.double().cpu().numpy()
        cand = rng.choice(len(pool), size=1 if j == K else 2 + int(np.log(max(C - K, 2))), p=w / w.sum() if w.sum() > 0 else None)
        dist = torch.minimum(best[None], (2 - 2 * pool[cand] @ pool.T).clamp_min(0))
        i = int(dist.sum(1).argmin())
        cen[j], best = pool[cand[i]], dist[i]
    old = None
    for _ in range(iters):
        g = x @ cen.T
        g[~ak, :K] = -9
        g[~an, K:] = -9
        p = g.argmax(1)
        if old is not None and bool((p == old).all()):
            break
        old = p
        s = base.clone().index_add_(0, p, x)
        empty = s.norm(dim=1) < 1e-9
        new = torch.nn.functional.normalize(s, dim=1)
        new[empty] = cen[empty]
        cen = new
    return p.cpu().numpy()


def load(path):
    with np.load(path) as z:
        d = {q: z[q] for q in z.files}
    K, C = int(d["num_known"]), int(d["num_classes"])
    out = {"K": K, "C": C}
    for s in ("lab", "du", "test"):
        out["x_" + s], out["y_" + s] = unit(d["x_" + s].astype(np.float64)), d["y_" + s].astype(np.int64)
        for h in ("cls", "part"):
            if f"{h}_{s}" in d:
                out[f"{h}_{s}"] = d[f"{h}_{s}"].astype(np.float64)
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--work", required=True)
    a.add_argument("--v14", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--seeds", default="0,1,2")
    a.add_argument("--group", default=",".join(GROUP), help="cac diem duoc chay km va band; moi diem deu chay head")
    a.add_argument("runs", nargs="+")
    a = a.parse_args()
    sys.path[:0] = [a.work, a.v14]
    from report_v8 import score
    from sowf_a6000 import eval_suite as ev, metrics as m
    os.makedirs(a.out, exist_ok=True)
    diem, chia = [], []
    for r in a.runs:
        name, path = r.split("=", 1)
        d, t0 = load(path), time.time()
        K, C = d["K"], d["C"]
        counts = np.bincount(np.concatenate([d["y_lab"], d["y_du"]]), minlength=C)
        for seed in (int(q) for q in a.seeds.split(",")):
            S = Scores(d, ev, seed)
            su = S("du")
            ku = S.sskm
            st = S("test")
            for split, s in (("Test", "test"), ("D_U", "du")):
                x, y, o, ss = d["x_" + s], d["y_" + s], (st if s == "test" else su), (S.sskm if s == "test" else ku)
                kn, n = y < K, len(y)
                fuse = S.logits(s).get("fuse")

                def put(score_name, cut, after, p, side=None):
                    row = {"run": name, "split": split, "seed": seed, "diem": score_name, "nguong": cut, "sau": after, **score(m, y, np.asarray(p, np.int64), K, C, counts)}
                    if side is not None:
                        row.update({"Known giu lai": 100 * side[kn].mean(), "Novel lot": 100 * side[~kn].mean()})
                    chia.append(row)
                put("khong chia", "-", "kmeans", ev.run_greedy_kmeans_gpu(x.astype(np.float32), C, seed=seed))
                put("khong chia", "-", "SSKM", ss)
                if fuse is not None and seed == 0:
                    put("khong chia", "-", "head", fuse.argmax(1))
                want = int(round(n * K / C)) if s == "test" else len(d["y_lab"])
                sides = [("oracle", "-", kn, None)]
                for q, v in o.items():
                    if seed == 0 or q == "margin":
                        diem.append({"run": name, "split": split, "seed": seed, "diem": q, "AUROC": auroc(v, kn), "FPR95": 100 * (v[~kn] >= np.quantile(v[kn], 0.05)).mean()})
                    top = np.zeros(n, bool)
                    top[np.argsort(-v, kind="stable")[:want]] = True
                    cut = gmm_cut(su[q])
                    sides += [(q, "count", top, np.abs(v - np.sort(v)[::-1][want - 1])), (q, "gmm", v >= cut, np.abs(v - cut))]
                for q, cut, side, gap in sides:
                    if fuse is not None and (seed == 0 or q == "margin"):
                        put(q, cut, "head", np.where(side, fuse[:, :K].argmax(1), K + fuse[:, K:].argmax(1)), side)
                    if q != "oracle" and q not in a.group.split(","):
                        continue
                    p = joint_km(x, d["x_lab"], d["y_lab"], K, C, side, ~side, seed)
                    if p is not None:
                        put(q, cut, "km", p, side)
                    if gap is not None:
                        free = gap <= np.quantile(gap, BAND)
                        p = joint_km(x, d["x_lab"], d["y_lab"], K, C, side | free, ~side | free, seed)
                        if p is not None:
                            put(q, cut, "band", p, side)
            print(f"{name} seed {seed}: xong, {time.time() - t0:.0f} s", flush=True)
    for f, rows in (("diem_ood.csv", diem), ("sau_khi_chia.csv", chia)):
        keys = list(dict.fromkeys(q for r in rows for q in r))
        with open(os.path.join(a.out, f), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows([{q: round(float(v), 3) if isinstance(v, (float, np.floating)) else v for q, v in r.items()} for r in rows])
    print("[XONG]", a.out, flush=True)


if __name__ == "__main__":
    main()
