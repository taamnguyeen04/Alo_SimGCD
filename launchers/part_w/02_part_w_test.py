"""Buoc A: part co lam w(x) bat duoc nhieu Novel hon khong. Buoc B: Nga B voi w moi (lop nho tren dac trung da luu).
CPU, khong can GPU. Nhan Novel va nhan Test chi dung khi cham diem.
python 02_part_w_test.py A            -> ket_qua_A.csv
python 02_part_w_test.py B --jobs 2   -> ket_qua_B.csv (chay lai se bo qua luot da xong)
"""
import argparse, json, os, subprocess, sys, time, warnings
if not sys.flags.utf8_mode:                # Windows: cac file nguon la UTF-8
    sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("step", choices=["A", "B", "worker"]); ap.add_argument("--gcd-root", default="D:/gcd-hosts"); ap.add_argument("--parts", default="parts_out")
ap.add_argument("--src", default="..", help="thu muc chua surrogate_train_v2.py, stage0_ep0_real_features.py, two_ideas_checks.py")
ap.add_argument("--jobs", type=int, default=2); ap.add_argument("--seeds", type=int, default=5, help="so seed cua buoc B"); a = ap.parse_args()
root = a.gcd_root.replace("\\", "/").rstrip("/") + "/"
import builtins
_open = builtins.open
class _Txt:                                # doc code nguon va doi duong dan cloud sang duong dan may nay, khong sua file goc
    def __init__(s, t): s.t = t
    def read(s): return s.t
def src_open(f, *k, **kw):
    f = str(f)
    if f.endswith(".py"):
        p = f if os.path.isabs(f) else os.path.join(a.src, f)
        return _Txt(_open(p, encoding="utf-8").read().replace("/mnt/user-data/uploads/gcd-hosts/", root).replace("R0='/mnt", "R0='" + root))
    return _open(f, *k, **kw)
G = {"open": src_open, "__name__": "surrogate"}
s = src_open("surrogate_train_v2.py").read(); exec(s[:s.index("if __name__=='__main__'")], G)
np, pd = G["np"], G["pd"]; r = G["r"]
KEYS = {"Aircraft": "aircraft", "Cars-IR10": "scars"}; VAR = ("mean", "M3", "M8")

def part_views(k):
    z = np.load(os.path.join(a.parts, KEYS[k] + "_parts_ep0.npz")); d = G["load"](G["FILES"][k]); d["name"] = k
    for q, y in (("lab", d["yl"]), ("du", d["yu"]), ("test", d["yt"])): assert np.array_equal(z["y_" + q], y), "thu tu dong khong khop cache: " + q
    V = {"mean": [(z["mean_lab"], z["mean_du"])]}
    for m in ("M3", "M8"): V[m] = [(z[m + "_lab"][:, j], z[m + "_du"][:, j]) for j in range(z[m + "_lab"].shape[1])]
    return d, V

def evidence(d, xl, xu, sd, F=5):          # log ty so hop ly tung lop: (D_U, diem lop minh cua D_L voi 5-fold, so anh moi lop)
    """Giong cv_own cu, khac mot diem: anh D_L bi giu lai van nam trong hiep phuong sai TONG, nhu anh D_U. Neu khong, nguong w bi lech khi dac trung nhieu."""
    l2 = G["l2"]; K, yl = d["K"], d["yl"]; xl, xu = l2(np.asarray(xl, float)), l2(np.asarray(xu, float))
    def lr(tr, y, pool, te):
        f = G["fit"](dict(xl=tr, yl=y, xu=pool), "pooled"); lam = np.maximum(f["g"][:r] - 1, 1e-3); S, n, _ = G["stat"](G["coords"](tr, f, r), y, K); return G["LL"](G["coords"](te, f, r), S, n, lam, True), n
    rng = np.random.default_rng(sd); fold = np.zeros(len(yl), int)
    for c in range(K): i = rng.permutation(np.where(yl == c)[0]); fold[i] = (np.arange(len(i)) + rng.integers(F)) % F
    own = np.zeros(len(yl))
    for q in range(F): t = fold == q; own[t] = lr(xl[~t], yl[~t], np.vstack([xu, xl[t]]), xl[t])[0][np.arange(t.sum()), yl[t]]
    L, n = lr(xl, yl, xu, xu); return L, own, n

def stepA():
    from sklearn.metrics import roc_auc_score
    rows = []
    for k in KEYS:
        if not os.path.exists(os.path.join(a.parts, KEYS[k] + "_parts_ep0.npz")): print("bo qua", k, ": chua co file part"); continue
        d, V = part_views(k); K, yl, yu = d["K"], d["yl"], d["yu"]; kn = yu < K; nl = np.bincount(yl, minlength=K); few = kn & (nl[np.minimum(yu, K - 1)] <= np.quantile(nl, .33))
        for sd in range(3):
            Lg, og, n = evidence(d, d["xl"], d["xu"], sd); rng = np.random.default_rng(sd); E = {"Global (moc)": (Lg, og)}
            for v in VAR:
                e = [evidence(d, x, u, sd) for x, u in V[v]]; Lp, op = sum(q[0] for q in e) / len(e), sum(q[1] for q in e) / len(e)   # trung binh cac part
                E["Global + " + v] = (Lg + Lp, og + op); E["chi " + v] = (Lp, op)
                if v == "M8":                       # doi chung: xao anh trong tung lop/tap, giu nguyen phan bo nhung pha lien ket anh-part
                    i = rng.permutation(len(yu)); j = np.concatenate([rng.permutation(np.where(yl == c)[0]) for c in range(K)]); jj = np.empty(len(yl), int); jj[np.concatenate([np.where(yl == c)[0] for c in range(K)])] = j
                    E["Global + M8 xao tron"] = (Lg + Lp[i], og + op[jj])
            for nm, (L, o) in E.items():
                w = G["pval"](L, o, yl, n).max(1); t = np.quantile(w[kn], .10)
                rows.append(dict(data=k, seed=sd, w=nm, Novel_bat_duoc=100 * (w[~kn] < t).mean(), kFew_loai_nham=100 * (w[few] < t).mean(), Known_loai_nham_tai_w01=100 * (w[kn] < .1).mean(), AUROC=100 * roc_auc_score(kn, w)))
        print(k, "xong", flush=True)
    R = pd.DataFrame(rows); R.to_csv("ket_qua_A.csv", index=False, encoding="utf-8"); print(R.groupby(["data", "w"], sort=False).mean(numeric_only=True).drop(columns="seed").round(1).to_string())

ARMS = ["host", "gate_global", "gate_part"]     # gate_global va gate_part chi khac nhau o cho co them part trong w
def worker():
    G["torch"].set_num_threads(1); os.makedirs("runs_B", exist_ok=True); base_state = G["state"]
    for sd in range(a.seeds):
        for k in KEYS:
            if not os.path.exists(os.path.join(a.parts, KEYS[k] + "_parts_ep0.npz")): continue
            for arm in ARMS:
                f = f"runs_B/{k}_{sd}_{arm}.json"
                try: os.close(os.open(f + ".lock", os.O_CREAT | os.O_EXCL))
                except FileExistsError: continue
                t = time.time(); d, V = part_views(k)
                G["state"] = base_state
                if arm != "host":
                    Lp = op = 0.
                    if arm == "gate_part": e = [evidence(d, x, u, sd) for x, u in V["M8"]]; Lp, op = sum(q[0] for q in e) / len(e), sum(q[1] for q in e) / len(e)
                    def state(g, s_, Lp=Lp, op=op):            # chi doi w; moi thu khac giu nguyen nhu Nga B
                        st = base_state(g, s_); L, o, n = evidence(g, g["xl"], g["xu"], s_); st["w"] = G["pval"](L + Lp, o + op, g["yl"], n).max(1); return st
                    G["state"] = state
                net, h, _ = G["train"](d, "i1_cl_head_gate" if arm != "host" else "host", sd, ytrue=d["yu"]); res = G["score"](d, net, arm, sd)
                json.dump([res, h, time.time() - t], _open(f, "w"), default=float); print(k, sd, arm, round(time.time() - t), "giay", flush=True)

def stepB():
    import glob
    for l in glob.glob("runs_B/*.lock"):
        if not os.path.exists(l[:-5]): os.remove(l)          # luot bi ngat giua chung
    ps = [subprocess.Popen([sys.executable, "-X", "utf8", __file__, "worker", "--gcd-root", a.gcd_root, "--parts", a.parts, "--src", a.src, "--seeds", str(a.seeds)]) for _ in range(a.jobs)]
    if any(p.wait() for p in ps): sys.exit("co tien trinh loi, xem thong bao o tren")
    R = pd.DataFrame([x for f in sorted(glob.glob("runs_B/*.json")) for x in json.load(_open(f))[0]]); R.to_csv("ket_qua_B.csv", index=False, encoding="utf-8")
    M = ["All", "Old", "New", "NK", "NN", "NKsh", "NNsh"]; CW = "CW chuan (gom cum tren Test)"
    R = R[((R.split == "Test") & R.scorer.isin([CW, "K-means"])) | ((R.split == "D_U") & R.scorer.isin(["PLDA+Cap-Ward", "K-means"]))]
    print(R.groupby(["split", "scorer", "data", "arm"], sort=False)[M].mean().round(1).to_string())
    b = R[R.arm == "host"]; D = R[R.arm != "host"].merge(b, on=["data", "seed", "split", "scorer"], suffixes=("", "_b"))
    for m in ("All", "New", "NK", "NN"): D["d" + m] = D[m] - D[m + "_b"]
    g = D.groupby(["split", "scorer", "data", "arm"], sort=False); print("\nHieu so voi BaCon: trung binh, do lech chuan giua cac seed, so seed All cao hon")
    print(pd.concat([g[["dAll", "dNew", "dNK", "dNN"]].mean(), g[["dAll", "dNew", "dNK"]].std().add_suffix("_sd"), g.dAll.apply(lambda x: f"{(x > 0).sum()}/{len(x)}").rename("All_hon"), g.dNK.apply(lambda x: f"{(x < 0).sum()}/{len(x)}").rename("NK_giam")], axis=1).round(1).to_string())
    print("\nHieu so voi BaCon, tung seed"); print(D.sort_values(["split", "scorer", "data", "arm", "seed"])[["split", "scorer", "data", "arm", "seed", "dAll", "dNew", "dNK", "dNN"]].round(1).to_string(index=False))

if __name__ == "__main__": {"A": stepA, "B": stepB, "worker": worker}[a.step]()
