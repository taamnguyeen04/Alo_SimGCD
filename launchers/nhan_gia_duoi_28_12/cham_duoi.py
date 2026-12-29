"""Cham 4 luot train moi (T, P) canh R cua vong truoc, va ap quy tac chot TRUOC khi co so. CPU, vai phut. Khong train, khong dung MNG.
  python cham_duoi.py --work <worktree_v8> --v14 <thu muc v14> --old ..\\sua_nhanh_novel_28_12\\runs --runs runs --out ket_qua
Nhan cua D_U va Test chi dung de cham diem.

CACH LAY NHAN DU DOAN
  dau ra mo hinh          argmax cua dau phan lop + 0,5 diem prototype
  buoc cuoi               sua.final_step: tinh lai tam lop tren D_U, bat dau tu dau ra mo hinh; moi lop Known nhan nhieu nhat bang so anh co nhan cua no.
                          D_U va Test deu theo tam gan nhat, Test khong bi gom. DAY LA THUOC DO CUA QUY TAC
  buoc cuoi, khong tran   nhu tren nhung khong gioi han so anh moi lop
  SSKM, Cap-Ward          gom rieng tung tap (3 seed gom), de so voi cac bang cu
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
COL = ("All", "Old", "New", "uFew", "kFew", "N->K", "N->N'", "K->N", "share N->K", "share N->N'", "starved")
OWN, END = "dau ra mo hinh", "buoc cuoi"
CHECK = {("in100", "D_U"): 79.2, ("in100", "Test"): 79.8, ("c100", "D_U"): 72.9, ("c100", "Test"): 74.1}   # R + buoc cuoi, Claude tinh 28/12

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True)
ap.add_argument("--v14", required=True)
ap.add_argument("--old", default="../sua_nhanh_novel_28_12/runs")
ap.add_argument("--runs", default="runs")
ap.add_argument("--out", default="ket_qua")
a = ap.parse_args()
sys.path[:0] = [a.work, a.v14]
from report_v8 import score
from sowf_a6000 import ebward_plugin as ebp, eval_suite as ev, metrics as m

sp = importlib.util.spec_from_file_location("sua", Path(__file__).resolve().parent / "code_duoi" / "model" / "sua.py")
sua = importlib.util.module_from_spec(sp)
sp.loader.exec_module(sua)

rows, err, logs, have = [], [], {}, []
for t in NAME:
    for arm in "RTP":
        d = Path(a.old) / f"sua_s0_{t}_R" if arm == "R" else Path(a.runs) / f"duoi_s0_{t}_{arm}"
        if not (d / "summary.json").is_file():
            print(f"[THIEU] {d}")
            continue
        s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        assert s["repair"] and s["bb_lr_scale"] == 0.1 and s["epochs"] == 100, f"{d}: sai cau hinh"
        assert (s.get("tail_quota", 0) > 0) == (arm != "R") and (s.get("image_proto", 0) > 0) == (arm == "P"), f"{d}: sai cau hinh"
        logs[t, arm] = s
        with np.load(d / "final_features.npz") as z:
            f = {k: z[k] for k in z.files}
        K, C = int(f["num_known"]), int(f["num_classes"])
        x = {k: sua.unit(f["x_" + k].astype(np.float64)) for k in ("lab", "du", "test")}
        y = {k: f["y_" + k].astype(np.int64) for k in ("lab", "du", "test")}
        own = {k: (f["cls_" + k].astype(np.float64) + 0.5 * f["part_" + k]).argmax(1) for k in ("du", "test")}
        cn = np.bincount(np.concatenate([y["lab"], y["du"]]), minlength=C)
        have.append((t, arm))

        def put(way, split, pred, seed=0):
            Y, pred = y[split], np.asarray(pred, np.int64)
            rows.append({"bo": t, "ban": arm, "tap": {"du": "D_U", "test": "Test"}[split], "cach": way, "seed gom": seed, **score(m, Y, pred, K, C, cn)})
            if way == END:
                q, kn = m.hungarian_match(Y, pred)[0], Y < K
                bad, toK = q != Y, (q >= 0) & (q < K)
                e = {"K->K'": (kn & bad & toK).sum(), "K->N": (kn & bad & ~toK).sum(), "N->K": (~kn & toK).sum(), "N->N'": (~kn & bad & ~toK).sum()}
                err.append({"bo": t, "ban": arm, "tap": rows[-1]["tap"], "tong anh": len(Y), "tong loi": int(bad.sum()), **{c: int(v) for c, v in e.items()},
                            **{"% " + c: round(100 * float(v) / max(int(bad.sum()), 1), 1) for c, v in e.items()}})

        for k in ("du", "test"):
            put(OWN, k, own[k])
        for way, q in ((END, 1.0), (END + ", khong tran", 0.0)):
            p, cen = sua.final_step(x["du"], x["lab"], y["lab"], own["du"], K, C, q)
            put(way, "du", p)
            put(way, "test", (x["test"] @ cen.T).argmax(1))
        for k in ("du", "test"):
            X = x[k].astype(np.float32)
            for seed in range(3):
                put("SSKM", k, ev.run_sskm_gpu(X, x["lab"].astype(np.float32), y["lab"], C, K, seed=seed), seed)
                put("Cap-Ward", k, ebp.eb_ward_merge(x[k], C, xl=x["lab"], yl=y["lab"], fine_labels=ev.run_greedy_kmeans_gpu(X, min(len(X), 2 * C), seed=seed), mode="cap_ward")["pred"], seed)
        print(f"[XONG] {t} {arm}", flush=True)

os.makedirs(a.out, exist_ok=True)
for name, q in (("tat_ca_so.csv", rows), ("loi_4_loai.csv", err)):
    if q:
        with open(os.path.join(a.out, name), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(q[0]))
            w.writeheader()
            w.writerows([{k: round(float(v), 3) if isinstance(v, (float, np.floating)) else v for k, v in r.items()} for r in q])
ways = list(dict.fromkeys(r["cach"] for r in rows))
v = lambda t, arm, way, split, c="All": float(np.mean([r[c] for r in rows if (r["bo"], r["ban"], r["cach"], r["tap"]) == (t, arm, way, split)]))
o = ["# Ket qua gioi han nhan gia theo co lop (seed 0)", "", "R = vong truoc (sua nhanh Novel). T = R + gioi han nhan gia theo co lop. P = T + prototype tren ca anh.", "",
     "## 1. All tren D_U, muc tieu chinh", "", "| cach | " + " | ".join(NAME.values()) + " |", "|---|---:|---:|", "| ProtoTail goc, dau ra mo hinh | 56.5 | 59.2 |",
     "| BaCon hoc cham, cach gom cu tot nhat (3 seed) | 76.5 (Cap-Ward) | 70.9 (SSKM) |", "| BaCon hoc cham + buoc cuoi, bat dau tu Cap-Ward (3 seed) | 77.7 | 72.7 |",
     "| BaCon hoc cham + buoc cuoi, rieng seed 0 | 78.8 | 73.7 |"]
for arm in "RTP":
    for w in (OWN, END):
        o.append(f"| {arm}, {w} | " + " | ".join(f"{v(t, arm, w, 'D_U'):.1f}" if (t, arm) in have else "thieu" for t in NAME) + " |")
o += ["", "## 2. Day du, tung cach", "", "| bo | ban | cach | tap | " + " | ".join(COL) + " |", "|---|---|---|---|" + "---:|" * len(COL)]
for t, arm in have:
    for w in ways:
        o += [f"| {NAME[t]} | {arm} | {w} | {s} | " + " | ".join(f"{v(t, arm, w, s, c):.1f}" for c in COL) + " |" for s in ("Test", "D_U")]
o += ["", "## 3. Bon loai loi sau buoc cuoi (so anh va % tren tong loi)", "", "| bo | ban | tap | tong loi | K->K' | K->N | N->K | N->N' |", "|---|---|---|---:|---:|---:|---:|---:|"]
o += [f"| {NAME[e['bo']]} | {e['ban']} | {e['tap']} | {e['tong loi']} | " + " | ".join(f"{e[c]} ({e['% ' + c]}%)" for c in ("K->K'", "K->N", "N->K", "N->N'")) + " |" for e in err]
o += ["", "## 4. Nhan gia o moi lan sua (chan doan, dung nhan that)", "", "So anh / % dung lop. Dau, giua, duoi = ba phan cac lop Known theo so anh co nhan.", "",
      "| bo | ban | epoch | Known dau | Known giua | Known duoi | Known dung lop | Novel | Novel dung lop | khong nhan |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
for (t, arm), s in logs.items():
    for r in s["repair_log"]:
        b = r.get("known_right_class_by_size", {})
        o.append(f"| {NAME[t]} | {arm} | {r['epoch']} | " + " | ".join(f"{b[c][0]} / {b[c][1]}" if c in b else "-" for c in ("head", "middle", "tail"))
                 + f" | {r['known_right_class']} | {r['pseudo_novel']} | {r['novel_right_class']} | {r['no_label']} |")
o += ["", "## 5. Quy tac, chot truoc khi co so (All sau buoc cuoi)", ""]
bad = [f"{t} {s}: {v(t, 'R', END, s):.1f}, can {q}" for (t, s), q in CHECK.items() if (t, "R") in have and abs(v(t, "R", END, s) - q) > 0.3]
o.append("- Kiem tra: R + buoc cuoi " + ("KHONG KHOP so cua Claude, dung lai va bao: " + "; ".join(bad) if bad else "khop so cua Claude" if all((t, "R") in have for t in NAME) else "chua kiem duoc, thieu R"))
state = {}
for arm in "TP":
    if not all((t, x_) in have for t in NAME for x_ in ("R", arm)):
        o.append(f"- {arm}: thieu luot, chua ap quy tac")
        continue
    g = {(t, s): v(t, arm, END, s) - v(t, "R", END, s) for t in NAME for s in ("D_U", "Test")}
    good = g["c100", "D_U"] >= 2 and g["in100", "D_U"] >= -0.5 and min(g[t, "Test"] for t in NAME) >= -1
    state[arm] = "DAT" if good else "KHONG DAT" if g["c100", "D_U"] < 1 else "CHUA RO"
    o.append(f"- {arm} tru R: " + ", ".join(f"{NAME[t]} {s} {q:+.1f}" for (t, s), q in g.items()) + f". {state[arm]}")
if len(state) == 2:
    mean = {arm: np.mean([v(t, arm, END, "D_U") for t in NAME]) for arm in "TP"}
    ok = [arm for arm in "TP" if state[arm] == "DAT"]
    pick = None if not ok else ok[0] if len(ok) == 1 else ("P" if mean["P"] - mean["T"] >= 1 else "T")
    end = f"DAT, chon {pick}" if pick else "KHONG DAT" if all(q == "KHONG DAT" for q in state.values()) else "CHUA RO"
    o += ["", f"**KET LUAN: {end}** (trung binh All D_U hai bo: T {mean['T']:.1f}, P {mean['P']:.1f})", ""]
Path(a.out, "tom_tat.md").write_text("\n".join(o), encoding="utf-8")
print("\n".join(o))
