"""Doc ket qua 4 luot train co / khong co buoc chia, theo luat chot TRUOC khi co so (plan 26/12, muc "Luat doc ket qua").
Thuoc do = trung binh cua Test All va D_U All, trung binh 3 seed k-means. Duoi 2 diem = chua phan biet duoc.
  python tom_tat_chia.py ket_qua_chia.csv
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

COL = ("All", "Old", "New", "uFew", "kFew", "N->K", "N->N'", "K->N", "share N->K", "share N->N'")
NAME = {"in100": "ImageNet-100-LT", "c100": "CIFAR-100-LT IR 100"}
NOW = {"in100": (89.2, 84.1), "c100": (84.3, 78.6)}       # ban hien tai, seed 0: BaCon + backbone hoc cham + MNG (Test, D_U)
OWN = ("centre+count", "centre+count/km")                 # chia roi gom rieng tung ben, dung cach chia cua B luc hoc
v = defaultdict(list)
for r in csv.DictReader(open(sys.argv[1], encoding="utf-8")):
    for c in COL + ("Known kept", "Novel leaked"):
        if r.get(c): v[r["run"], r["split"], r["way"], c].append(float(r[c]))
v = {k: sum(q) / len(q) for k, q in v.items()}
sets = [d for d in NAME if (f"{d}_A", "Test", "MNG", "All") in v and (f"{d}_B", "Test", "MNG", "All") in v]
m = lambda d, a, w, c="All": (v[f"{d}_{a}", "Test", w, c] + v[f"{d}_{a}", "D_U", w, c]) / 2
print("## Bang so\n\n| bo | ban | gom bang | tap | " + " | ".join(COL) + " |\n|---|---|---|---|" + "---:|" * len(COL))
for d in sets:
    for a in "AB":
        for w in ("k-means", "MNG") + (OWN if a == "B" else ()):
            for s in ("Test", "D_U"):
                print(f"| {NAME[d]} | {a} | {w} | {s} | " + " | ".join(f"{v[f'{d}_{a}', s, w, c]:.1f}" for c in COL) + " |")
print("\n## Nhanh Pseudo va buoc chia\n")
for d in sets:
    for a in "AB":
        f = Path("runs") / f"chia_s0_{d}_{a}" / "summary.json"
        if f.is_file():
            q = json.loads(f.read_text(encoding="utf-8"))
            assert q["split_first"] == (a == "B"), f
            l = q["pseudo"]
            print(f"- {NAME[d]} {a}: pseudo Known them {q['pseudo_known_added']} anh (that su Known {sum(x['known_true_side'] for x in l)}, dung lop {sum(x['known_right_class'] for x in l)}); "
                  f"pseudo Novel them {q['pseudo_novel_added']} anh (that su Novel {sum(x['novel_true_side'] for x in l)}); prototype duoc cap nhat {q['bank_updated']}")
            print("    buoc chia (B dung, A chi ghi lai) epoch: giu Known / lot Novel / AUROC: " + "; ".join(f"{x['epoch']}: {x['known_kept']:.0f}/{x['novel_leaked']:.0f}/{x['auroc']:.0f}" for x in q["split"]))
            if q["pseudo_novel_added"] == 0:
                print(f"    LUU Y: ban {a} khong them duoc anh Novel nao, khong duoc goi la da thu du Pseudo.")
two = len(sets) == 2


def verdict(x, new):
    """x, new: chenh B tru A o tung bo. Luat can ca hai bo."""
    if not two: return "CHUA DU HAI BO, chua ap luat"
    if all(q >= 2 for q in x) and all(q >= 0 for q in new): return "CO ICH"
    return "CO HAI" if all(q <= -2 for q in x) else "CHUA RO"


print("\n## Luat\n")
show = lambda x: ", ".join(f"{NAME[d]} {q:+.1f}" for d, q in zip(sets, x))
for i, w in enumerate(("k-means", "MNG"), 1):
    x, n = [m(d, "B", w) - m(d, "A", w) for d in sets], [m(d, "B", w, "New") - m(d, "A", w, "New") for d in sets]
    print(f"{i}. B tru A, cung gom bang {w}: All {show(x)}; New {show(n)}. KET LUAN: {verdict(x, n)}")
won = []
for w in ("k-means",) + OWN:
    x = [m(d, "B", w) - m(d, "A", "MNG") for d in sets]
    print(f"3. B gom bang {w} tru A gom bang MNG: All {show(x)}")
    if two and all(q >= 2 for q in x): won.append(w)
print("   KET LUAN: " + (f"THAY DUOC MNG bang {won}" if won else "KHONG THAY DUOC MNG" if two else "CHUA DU HAI BO, chua ap luat"))
x = [m(d, "B", "MNG") - sum(NOW[d]) / 2 for d in sets]
print(f"4. B gom bang MNG tru ban hien tai (seed 0): All {show(x)}. KET LUAN: " + ("CHAY THEM SEED 1, 2 ROI MOI BAN" if two and all(q >= 2 for q in x) else "KHONG DOI HUONG" if two else "CHUA DU HAI BO"))
