"""Bang va luat cho dot thu diem OOD truoc ProtoTail. Luat chot ngay 27/12/2026, sau khi da thay so uoc luong cua cac diem
tinh tu dac trung (centre, ncm, Maha...), nhung TRUOC khi co so nao tu dau phan lop va kho prototype cua ProtoTail (cls, part, fuse).

Thuoc do M = trung binh cua All tren Test va All tren D_U (trung binh 3 seed chia nhom). Moc = cach khong chia tot nhat tren bo do (kmeans, SSKM, head).
Mot "cach" = diem OOD + nguong + buoc sau khi chia. Bo chinh: in100_A va c100_A. in100_late chi de doi chieu.
  DAT         co mot cach duy nhat hon moc tu 2 diem M tro len tren CA HAI bo chinh, va New (trung binh Test, D_U) khong thap hon New cua moc qua 1 diem
  KHONG DAT   khong co cach duy nhat nao hon moc tu 1 diem M tro len tren ca hai bo chinh
  CHUA RO     con lai
Vi thu nhieu cach, bang "chon cheo" chon cach tot nhat tren bo nay roi doc diem tren bo kia: day la con so nen tin.
  python tom_tat_ood.py ket_qua          in ra man hinh va ghi ket_qua/tom_tat.md
"""
import sys

import pandas as pd

MAIN = ["in100_A", "c100_A"]
WAY = ["diem", "nguong", "sau"]
sys.stdout.reconfigure(encoding="utf-8")
out = sys.argv[1]
fh = open(out + "/tom_tat.md", "w", encoding="utf-8")


def say(*x):
    print(*x)
    print(*x, file=fh)


def md(t):
    t = t.reset_index()
    say("| " + " | ".join(map(str, t.columns)) + " |\n|" + "---|" * len(t.columns))
    for r in t.itertuples(index=False):
        say("| " + " | ".join(f"{v:.1f}" if isinstance(v, float) else str(v) for v in r) + " |")
    say()


o = pd.read_csv(out + "/diem_ood.csv")
d = pd.read_csv(out + "/sau_khi_chia.csv")
say("## 1. Diem OOD: AUROC (cao la tot) va FPR95 (thap la tot)\n")
g = o.groupby(["diem", "run", "split"], sort=False)[["AUROC", "FPR95"]].mean().unstack(["run", "split"])
g.columns = [f"{b} {c} {a}" for a, b, c in g.columns]
g["TB AUROC 2 bo chinh"] = g[[c for c in g if c.endswith("AUROC") and c.split()[0] in MAIN]].mean(axis=1)
md(g.sort_values("TB AUROC 2 bo chinh", ascending=False))

M, info = {}, {}
for run in d["run"].unique():
    q = d[d["run"] == run]
    a = q.groupby(WAY + ["split"], sort=False).mean(numeric_only=True)
    test, du = a.xs("Test", level="split"), a.xs("D_U", level="split")
    t = pd.DataFrame({"M": (test["All"] + du["All"]) / 2, "New TB": (test["New"] + du["New"]) / 2})
    for c in ("All", "Old", "New", "uFew", "N->K", "N->N'", "share N->K", "share N->N'", "Known giu lai", "Novel lot"):
        t["Test " + c], t["D_U " + c] = test[c], du[c]
    t = t.sort_values("M", ascending=False)
    ref = t[t.index.get_level_values(0) == "khong chia"]
    M[run], info[run] = t, (ref.index[0][2], float(ref["M"].iloc[0]), float(ref["New TB"].iloc[0]))
    real = t[~t.index.get_level_values(0).isin(["khong chia", "oracle"])]
    say(f"## 2. {run}: moc = {info[run][0]} (M {info[run][1]:.1f}), sau do 12 cach tot nhat, GEN va diem cu, va muc tran oracle\n")
    keep = list(real.index[:12]) + [w for w in real.index if w[0] in ("centre", "GEN:fuse") and w[1] == "count"]
    md(pd.concat([ref, real.loc[list(dict.fromkeys(keep))], t[t.index.get_level_values(0) == "oracle"]]))

say("## 3. Luat\n")
if not all(r in M for r in MAIN):
    sys.exit("THIEU mot bo chinh: khong ket luan.")
gain = {r: M[r].loc[~M[r].index.get_level_values(0).isin(["khong chia", "oracle"]), "M"] - info[r][1] for r in MAIN}
new = {r: M[r]["New TB"] - info[r][2] for r in MAIN}
both = pd.DataFrame({**{f"{r} hon moc": gain[r] for r in MAIN}, **{f"{r} New hon moc": new[r].reindex(gain[r].index) for r in MAIN}}).dropna()
both["kem nhat trong hai bo"] = both[[f"{r} hon moc" for r in MAIN]].min(axis=1)
md(both.sort_values("kem nhat trong hai bo", ascending=False).head(8))
ok = both[(both["kem nhat trong hai bo"] >= 2) & (both[[f"{r} New hon moc" for r in MAIN]].min(axis=1) >= -1)]
best = {r: float(gain[r].max()) for r in MAIN}
say("Chon cheo:")
for i, r in enumerate(MAIN):
    w = both[f"{MAIN[1 - i]} hon moc"].idxmax()
    say(f"- chon tren {MAIN[1 - i]}: {' + '.join(w)}; doc tren {r}: {both.loc[w, r + ' hon moc']:+.1f} so voi moc")
say(f"\nCach tot nhat rieng tung bo: " + ", ".join(f"{r} {best[r]:+.1f}" for r in MAIN))
say("KET LUAN:", "DAT, " + " + ".join(ok.index[0]) if len(ok) else "KHONG DAT" if both["kem nhat trong hai bo"].max() < 1 else "CHUA RO")
