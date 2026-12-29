"""Cham 4 luot train (S = chi hoc cham backbone, R = hoc cham + sua nhanh Novel) va ap quy tac chot TRUOC khi co so. CPU, vai phut. Khong train, khong dung MNG.
  python cham_sua.py --work <worktree_v8> --v14 <thu muc v14> --runs runs --out ket_qua
Nhan cua D_U va Test chi dung de cham diem.

CACH LAY NHAN DU DOAN
  dau ra mo hinh   argmax cua dau phan lop + 0,5 diem prototype. KHONG gom cum. Day la thuoc do cua quy tac
  chi phan lop / chi prototype   tung phan rieng
  dat lai prototype   gom D_U bang Cap-Ward, moi anh theo tam gan nhat; Test khong bi gom
  k-means, SSKM, Cap-Ward   gom rieng tung tap, de so voi cac bang cu
"""
import argparse
import csv
import importlib.util
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "4")
import numpy as np

NAME = {"in100": "ImageNet-100-LT", "c100": "CIFAR-100-LT IR 100"}
BAR = {"in100": (75.9, "k-means"), "c100": (73.8, "SSKM")}     # BaCon hoc cham, cach gom cu tot nhat, trung binh 3 seed
OLD = {"in100": (57.7, 56.5), "c100": (65.9, 59.2)}            # dau ra cua ProtoTail goc (nhanh A ngay 26/12), All Test / D_U
COL = ("All", "Old", "New", "uFew", "kFew", "N->K", "N->N'", "K->N", "share N->K", "share N->N'", "starved")
OWN = "dau ra mo hinh"

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True)
ap.add_argument("--v14", required=True)
ap.add_argument("--runs", default="runs")
ap.add_argument("--out", default="ket_qua")
a = ap.parse_args()
sys.path[:0] = [a.work, a.v14]
from report_v8 import score
from sowf_a6000 import ebward_plugin as ebp, eval_suite as ev, metrics as m

sp = importlib.util.spec_from_file_location("sua", Path(__file__).resolve().parent / "code_sua" / "model" / "sua.py")
sua = importlib.util.module_from_spec(sp)
sp.loader.exec_module(sua)


def auroc(s, k):
    from scipy.stats import rankdata
    n, u = k.sum(), (~k).sum()
    return 100 * (rankdata(s)[k].sum() - n * (n + 1) / 2) / (n * u)


rows, err, ood, logs, have = [], [], [], {}, []
for t in NAME:
    for arm in "SR":
        d = Path(a.runs) / f"sua_s0_{t}_{arm}"
        if not (d / "summary.json").is_file():
            print(f"[THIEU] {d}")
            continue
        s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        assert s["repair"] == (arm == "R") and s["bb_lr_scale"] == 0.1 and s["epochs"] == 100, f"{d}: sai cau hinh"
        logs[t, arm] = s
        with np.load(d / "final_features.npz") as z:
            f = {k: z[k] for k in z.files}
        K, C = int(f["num_known"]), int(f["num_classes"])
        x = {k: sua.unit(f["x_" + k].astype(np.float64)) for k in ("lab", "du", "test")}
        y = {k: f["y_" + k].astype(np.int64) for k in ("lab", "du", "test")}
        cn = np.bincount(np.concatenate([y["lab"], y["du"]]), minlength=C)
        have.append((t, arm))
        proto = []
        for seed in range(3):
            g = sua.cap_ward(x["du"], x["lab"], y["lab"], K, C, ev.run_greedy_kmeans_gpu(x["du"].astype(np.float32), 2 * C, seed=seed))
            q = np.zeros((C, x["du"].shape[1]))
            np.add.at(q, g, x["du"])
            np.add.at(q, y["lab"], x["lab"])
            proto.append(sua.unit(q))
        mu = np.zeros((K, x["lab"].shape[1]))
        np.add.at(mu, y["lab"], x["lab"])
        for split, k in (("Test", "test"), ("D_U", "du")):
            X, Y, kn = x[k], y[k], y[k] < K
            z = X @ sua.unit(mu).T / 0.1
            p = np.exp(z - z.max(1, keepdims=True))
            ood.append((t, arm, split, auroc(sua.gen_score(p / p.sum(1, keepdims=True)), kn)))

            def put(way, pred, seed=0):
                pred = np.asarray(pred, np.int64)
                rows.append({"bo": t, "ban": arm, "tap": split, "cach": way, "seed gom": seed, **score(m, Y, pred, K, C, cn)})
                if way == OWN:
                    q = m.hungarian_match(Y, pred)[0]
                    bad, toK = q != Y, (q >= 0) & (q < K)
                    e = {"K->K'": (kn & bad & toK).sum(), "K->N": (kn & bad & ~toK).sum(), "N->K": (~kn & toK).sum(), "N->N'": (~kn & bad & ~toK).sum()}
                    err.append({"bo": t, "ban": arm, "tap": split, "tong anh": len(Y), "tong loi": int(bad.sum()), **{c: int(v) for c, v in e.items()},
                                **{"% " + c: round(100 * float(v) / max(int(bad.sum()), 1), 1) for c, v in e.items()}})
            c_, r_ = f["cls_" + k].astype(np.float64), f["part_" + k].astype(np.float64)
            put(OWN, (c_ + 0.5 * r_).argmax(1))
            put("chi phan lop", c_.argmax(1))
            put("chi prototype", r_.argmax(1))
            for seed in range(3):
                X32 = X.astype(np.float32)
                put("dat lai prototype", (X @ proto[seed].T).argmax(1), seed)
                put("k-means", ev.run_greedy_kmeans_gpu(X32, C, seed=seed), seed)
                put("SSKM", ev.run_sskm_gpu(X32, x["lab"].astype(np.float32), y["lab"], C, K, seed=seed), seed)
                put("Cap-Ward", ebp.eb_ward_merge(X, C, xl=x["lab"], yl=y["lab"], fine_labels=ev.run_greedy_kmeans_gpu(X32, min(len(X), 2 * C), seed=seed), mode="cap_ward")["pred"], seed)
        print(f"[XONG] {t} {arm}", flush=True)

os.makedirs(a.out, exist_ok=True)
for name, q in (("tat_ca_so.csv", rows), ("loi_4_loai.csv", err)):
    if q:
        with open(os.path.join(a.out, name), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(q[0]))
            w.writeheader()
            w.writerows([{k: round(float(v), 3) if isinstance(v, (float, np.floating)) else v for k, v in r.items()} for r in q])
ways = list(dict.fromkeys(r["cach"] for r in rows))
v = lambda t, arm, way, split, c: float(np.mean([r[c] for r in rows if (r["bo"], r["ban"], r["cach"], r["tap"]) == (t, arm, way, split)]))
M = lambda t, arm, way, c="All": (v(t, arm, way, "Test", c) + v(t, arm, way, "D_U", c)) / 2
o = ["# Ket qua 4 luot sua nhanh Novel (seed 0)", "", "S = ProtoTail hoc cham backbone. R = S + sua nhanh Novel. M = trung binh All cua Test va D_U.", "", "## 1. Dau ra cua chinh mo hinh, khong gom cum", "",
     "| bo | ban | tap | " + " | ".join(COL) + " |", "|---|---|---|" + "---:|" * len(COL)]
line = lambda t, arm, way, s: " | ".join(f"{v(t, arm, way, s, c):.1f}" for c in COL)
for t, arm in have:
    o += [f"| {NAME[t]} | {arm} | {s} | {line(t, arm, OWN, s)} |" for s in ("Test", "D_U")]
o += ["", "ProtoTail goc (26/12, hoc toc do thuong), All Test / D_U: " + "; ".join(f"{NAME[t]} {OLD[t][0]} / {OLD[t][1]}" for t in NAME) + ".", "", "## 2. Bon loai loi cua dau ra mo hinh (so anh va % tren tong loi)", "",
      "| bo | ban | tap | tong loi | K->K' | K->N | N->K | N->N' |", "|---|---|---|---:|---:|---:|---:|---:|"]
o += [f"| {NAME[e['bo']]} | {e['ban']} | {e['tap']} | {e['tong loi']} | " + " | ".join(f"{e[c]} ({e['% ' + c]}%)" for c in ("K->K'", "K->N", "N->K", "N->N'")) + " |" for e in err]
o += ["", "## 3. Cac cach lay nhan khac", "", "| bo | ban | cach | M | tap | " + " | ".join(COL) + " |", "|---|---|---|---:|---|" + "---:|" * len(COL)]
for t, arm in have:
    for w in ways[1:]:
        o += [f"| {NAME[t]} | {arm} | {w} | {M(t, arm, w):.1f} | {s} | {line(t, arm, w, s)} |" for s in ("Test", "D_U")]
o += ["", "## 4. AUROC cua GEN tren tam lop Known", ""] + [f"- {NAME[t]} {arm}, {s}: {q:.1f}" for t, arm, s, q in ood]
o += ["", "## 5. Moi lan sua (chi co o ban R)", "", "| bo | epoch | pseudo Known | pseudo Novel | khong nhan | Known dung phia | Known dung lop | Novel dung phia | Novel dung lop | cot Novel mo hinh dang dung truoc khi sua |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
for (t, arm), s in logs.items():
    o += [f"| {NAME[t]} | " + " | ".join(str(r[c]) for c in ("epoch", "pseudo_known", "pseudo_novel", "no_label", "known_right_side", "known_right_class", "novel_right_side", "novel_right_class", "novel_columns_used_before")) + " |" for r in s["repair_log"]]
o += ["", "## 6. Quy tac, chot truoc khi co so", ""]
two = [t for t in NAME if (t, "S") in have and (t, "R") in have]
gain = {t: M(t, "R", OWN) - M(t, "S", OWN) for t in two}
for t in two:
    o.append(f"- {NAME[t]}: M cua S {M(t, 'S', OWN):.1f}, cua R {M(t, 'R', OWN):.1f}, R tru S {gain[t]:+.1f}; New {M(t, 'R', OWN, 'New') - M(t, 'S', OWN, 'New'):+.1f}; moc BaCon hoc cham + {BAR[t][1]} {BAR[t][0]}, R tru moc {M(t, 'R', OWN) - BAR[t][0]:+.1f}")
if len(two) < 2:
    end = "CHUA DU HAI BO, chua ap quy tac"
elif all(gain[t] >= 3 and M(t, "R", OWN) >= BAR[t][0] for t in two):
    end = "DAT"
elif any(gain[t] < 1 for t in two):
    end = "KHONG DAT"
else:
    end = "CHUA RO" + ("" if all(M(t, "R", OWN) >= BAR[t][0] for t in two) else " (co bo con thua moc BaCon hoc cham)")
o += ["", f"**KET LUAN: {end}**", ""]
Path(a.out, "tom_tat.md").write_text("\n".join(o), encoding="utf-8")
print("\n".join(o))
