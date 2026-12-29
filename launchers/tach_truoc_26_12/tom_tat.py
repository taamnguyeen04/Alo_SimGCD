"""Doc csv cua hard_split_test.py, in bang markdown va ket luan theo luat chot TRUOC khi co so.
Thuoc do = trung binh cua Test All va D_U All, trung binh 3 seed k-means, dac trung global (CLS). Ban concat chi bao kem.
  THUA      tren ca 3 checkpoint ProtoTail, cach chia that tot nhat (chon sau khi biet so) van duoi MNG
  THANG     cung mot cach chia that tren MNG o ca 3 checkpoint, va New trung binh khong thap hon
  CHUA RO   con lai
oracle = chia dung 100% bang dap an, chi de biet tran, khong tinh vao luat.
  python tom_tat.py ket_qua.csv
"""
import csv
import sys
from collections import defaultdict

PT = ("c100_full", "in100_full", "in100_late")
COL = ("All", "Old", "New", "uFew", "kFew", "N->K", "N->N'", "K->N", "share N->K", "share N->N'", "AUROC", "Known kept", "Novel leaked")
v = defaultdict(list)
for r in csv.DictReader(open(sys.argv[1], encoding="utf-8")):
    for c in COL:
        if r.get(c): v[r["run"], r["split"], r["way"], c].append(float(r[c]))
v = {k: sum(q) / len(q) for k, q in v.items()}
runs = list(dict.fromkeys(k[0] for k in v))
ways = list(dict.fromkeys(k[2] for k in v))
real = [w for w in ways if w not in ("k-means", "SSKM", "MNG") and not w.startswith("oracle")]
m = lambda r, w, c="All": (v[r, "Test", w, c] + v[r, "D_U", w, c]) / 2 if (r, "Test", w, c) in v and (r, "D_U", w, c) in v else float("-inf")
best = {r: max(real, key=lambda w: m(r, w)) for r in runs}
print("| checkpoint | tap | cach | " + " | ".join(COL) + " |\n|---|---|---|" + "---:|" * len(COL))
for r in runs:
    for sp in ("Test", "D_U"):
        for w in ("k-means", "SSKM", "MNG", best[r], "oracle"):
            print(f"| {r} | {sp} | {w}{' (tot nhat)' if w == best[r] else ''} | " + " | ".join(f"{v[r, sp, w, c]:.1f}" if (r, sp, w, c) in v else "-" for c in COL) + " |")
print("\nHieu voi MNG, trung binh Test va D_U:")
for r in runs:
    print(f"  {r}: tot nhat {best[r]} {m(r, best[r]) - m(r, 'MNG'):+.1f} All, {m(r, best[r], 'New') - m(r, 'MNG', 'New'):+.1f} New; chia dung 100% {m(r, 'oracle') - m(r, 'MNG'):+.1f} All; k-means {m(r, 'k-means') - m(r, 'MNG'):+.1f} All")
for kind in ("global", "concat"):
    q = [f"{p}__{kind}" for p in PT]
    if not all(p in runs for p in q):
        print(f"{kind}: thieu {[p for p in q if p not in runs]}, chua ap luat")
        continue
    win = [w for w in real if all(m(p, w) > m(p, "MNG") for p in q) and sum(m(p, w, "New") - m(p, "MNG", "New") for p in q) >= 0]
    print(f"KET LUAN {kind}{' (chinh)' if kind == 'global' else ' (bao kem)'}:", "THUA" if all(m(p, best[p]) < m(p, "MNG") for p in q) else f"THANG {win}" if win else "CHUA RO")
