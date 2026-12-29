"""B4 (CPU, no training): Evaluate label-free criteria to predict when two Novel prototypes
from pseudo_groups(..., groups=K+2(C-K)) belong to the same true class.
Labels (y_du) are used ONLY to score Precision and Recall against the B4 bar:
  Precision >= 70% on ALL 3 sets AND Recall >= 20% of same-class Novel prototype pairs.
"""
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "worktree_v8"))
from sowf_a6000.proto_evidence import pseudo_groups, _l2
from sowf_a6000.ebward_plugin import eb_ward_merge


def analyze_run(npz_path: Path, seed: int = 0):
    d = np.load(npz_path)
    xl, yl = _l2(d["x_lab"].astype(np.float64)), d["y_lab"].astype(np.int64)
    xu, yu = _l2(d["x_du"].astype(np.float64)), d["y_du"].astype(np.int64)
    K, C = int(d["num_known"]), int(d["num_classes"])
    G = K + 2 * (C - K)

    # 1. Exact pseudo_groups(..., groups=K+2(C-K))
    p, fine = pseudo_groups(xu, C, xl, yl, seed=seed, return_fine=True, groups=G)

    # Also Cap-Ward merge from 2C -> C (same fine) for tree-sibling baseline
    cw_c = eb_ward_merge(xu, C, xl=xl, yl=yl, fine_labels=fine, mode="cap_ward")["pred"]

    # Build Novel prototypes (only live ones in K..G-1)
    nov_ids = [g for g in range(K, G) if (p == g).any()]
    M = len(nov_ids)
    id2idx = {g: i for i, g in enumerate(nov_ids)}

    # All live prototypes (Known + Novel) for global NN checks
    all_cen = np.zeros((G, xu.shape[1]), dtype=np.float64)
    all_cnt = np.zeros(G, dtype=np.float64)
    np.add.at(all_cen, yl, xl)
    np.add.at(all_cnt, yl, 1.0)
    np.add.at(all_cen, p, xu)
    np.add.at(all_cnt, p, 1.0)
    all_cen = _l2(all_cen)

    cen = all_cen[nov_ids]  # [M, D]
    cnt = np.array([(p == g).sum() for g in nov_ids], dtype=np.float64)

    # Ground truth majority class of each Novel prototype (for SCORING ONLY)
    maj = np.zeros(M, dtype=np.int64)
    pur = np.zeros(M, dtype=np.float64)
    for i, g in enumerate(nov_ids):
        bc = np.bincount(yu[p == g], minlength=C)
        maj[i] = int(bc.argmax())
        pur[i] = float(bc.max() / bc.sum())

    # True same-class pairs among Novel prototypes (only counting true Novel majority classes, or all same maj)
    same_cls = (maj[:, None] == maj[None, :]) & (maj[:, None] >= K)
    triu = np.triu(np.ones((M, M), dtype=bool), 1)
    gt_pairs = same_cls & triu

    # Also check how many Novel images have another prototype with same maj
    nov_img_has_sib = 0
    nov_img_tot = 0
    for i, g in enumerate(nov_ids):
        if maj[i] >= K:
            has_s = bool((same_cls[i].sum() - 1) > 0)
            n_g = int((p == g).sum())
            nov_img_tot += n_g
            if has_s:
                nov_img_has_sib += n_g

    # --- Label-free features for pairs (i, j) ---
    # 1. Cap-Ward C-level tree sibling (same C-macro group via majority vote of members)
    cw_grp = np.array([int(np.bincount(cw_c[p == g]).argmax()) for g in nov_ids])
    tree_sib = (cw_grp[:, None] == cw_grp[None, :]) & triu

    # 2. Cosine similarity between Novel centroids & global mutual 1-NN
    sim_all = all_cen @ all_cen.T
    np.fill_diagonal(sim_all, -2.0)
    sim_all[:, all_cnt < 1] = -2.0
    nn1_global = sim_all.argmax(axis=1)
    mut_nn_global = np.zeros((M, M), dtype=bool)
    for i, gi in enumerate(nov_ids):
        gj = int(nn1_global[gi])
        if gj in id2idx and int(nn1_global[gj]) == gi:
            mut_nn_global[i, id2idx[gj]] = True
    mut_nn_global &= triu

    sim_nov = cen @ cen.T
    np.fill_diagonal(sim_nov, -2.0)
    nn1_nov = sim_nov.argmax(axis=1)
    mut_nn_nov = (nn1_nov[:, None] == np.arange(M)[None, :]) & (nn1_nov[None, :] == np.arange(M)[:, None]) & triu

    # 3. Within-cluster spread (mean cosine distance to own centroid, EB shrunk for small clusters)
    rad = np.zeros(M, dtype=np.float64)
    for i, g in enumerate(nov_ids):
        pts = xu[p == g]
        rad[i] = float(np.mean(1.0 - pts @ cen[i]))
    med_rad = float(np.median(rad[cnt >= 3])) if (cnt >= 3).any() else float(np.median(rad))
    rad_eb = (cnt * rad + 3.0 * med_rad) / (cnt + 3.0)
    dist_mat = 1.0 - (cen @ cen.T)
    # Fisher / DB ratio: centroid distance / (rad_i + rad_j)
    db_ratio = dist_mat / np.maximum(rad_eb[:, None] + rad_eb[None, :], 1e-6)

    # 4. 2nd-nearest prototype bridge: for members of i, how often is j the closest OTHER prototype (out of all G)?
    s_u_all = xu @ all_cen.T  # [Nu, G]
    s_u_all[:, all_cnt < 1] = -2.0
    # Mask own prototype p[u]
    s_u_other = s_u_all.copy()
    s_u_other[np.arange(len(xu)), p] = -2.0
    second_proto = s_u_other.argmax(axis=1)
    p2_frac = np.zeros((M, M), dtype=np.float64)
    for i, gi in enumerate(nov_ids):
        sel = (p == gi)
        sp = second_proto[sel]
        for j, gj in enumerate(nov_ids):
            if i != j:
                p2_frac[i, j] = float((sp == gj).mean())
    bridge_2nd_mean = 0.5 * (p2_frac + p2_frac.T)
    bridge_2nd_min = np.minimum(p2_frac, p2_frac.T)

    # 5. k-NN image graph bridge (k=5 in D_U): fraction of 5-NN edges of cluster i landing in cluster j
    s_uu = xu @ xu.T
    np.fill_diagonal(s_uu, -2.0)
    top5 = np.argpartition(-s_uu, 5, axis=1)[:, :5]  # [Nu, 5]
    top5_p = p[top5]  # [Nu, 5]
    knn_frac = np.zeros((M, M), dtype=np.float64)
    for i, gi in enumerate(nov_ids):
        nb = top5_p[p == gi].ravel()
        for j, gj in enumerate(nov_ids):
            if i != j:
                knn_frac[i, j] = float((nb == gj).mean())
    knn_mean = 0.5 * (knn_frac + knn_frac.T)
    knn_min = np.minimum(knn_frac, knn_frac.T)

    # 6. Bimodality / valley check along connecting axis (c_i - c_j) for pairs with cos > 0.3
    # Project members of i U j onto unit axis u = (c_j - c_i)/||c_j - c_i||, check overlap / gap at midpoint
    mid_overlap = np.zeros((M, M), dtype=np.float64)
    for i, gi in enumerate(nov_ids):
        pi_pts = xu[p == gi]
        for j in range(i + 1, M):
            if sim_nov[i, j] < 0.25:
                continue
            gj = nov_ids[j]
            pj_pts = xu[p == gj]
            diff = cen[j] - cen[i]
            nrm = np.linalg.norm(diff)
            if nrm < 1e-8:
                continue
            u_vec = diff / nrm
            proj_i = (pi_pts - cen[i]) @ u_vec / nrm  # 0 at c_i, 1 at c_j
            proj_j = (pj_pts - cen[i]) @ u_vec / nrm
            both = np.concatenate([proj_i, proj_j])
            # share of points in middle strip [0.35, 0.65]
            mid_overlap[i, j] = float(((both >= 0.35) & (both <= 0.65)).mean())
            mid_overlap[j, i] = mid_overlap[i, j]

    def score_mask(mask):
        m = mask & triu
        tp = int((m & gt_pairs).sum())
        pred = int(m.sum())
        gt = int(gt_pairs.sum())
        prec = tp / pred if pred > 0 else float("nan")
        rec = tp / gt if gt > 0 else float("nan")
        return prec, rec, tp, pred, gt

    crit = {
        "cap_ward_tree": tree_sib,
        "mut_nn_global": mut_nn_global,
        "mut_nn_nov": mut_nn_nov,
        "db_ratio<0.6": db_ratio < 0.6,
        "db_ratio<0.8": db_ratio < 0.8,
        "db_ratio<1.0": db_ratio < 1.0,
        "mut_gl & db<0.8": mut_nn_global & (db_ratio < 0.8),
        "mut_gl & db<1.0": mut_nn_global & (db_ratio < 1.0),
        "mut_gl & db<1.2": mut_nn_global & (db_ratio < 1.2),
        "2nd_mean>=0.30": bridge_2nd_mean >= 0.30,
        "2nd_mean>=0.40": bridge_2nd_mean >= 0.40,
        "2nd_mean>=0.50": bridge_2nd_mean >= 0.50,
        "2nd_min>=0.25": bridge_2nd_min >= 0.25,
        "2nd_min>=0.35": bridge_2nd_min >= 0.35,
        "knn5_mean>=0.15": knn_mean >= 0.15,
        "knn5_mean>=0.20": knn_mean >= 0.20,
        "knn5_mean>=0.25": knn_mean >= 0.25,
        "knn5_min>=0.10": knn_min >= 0.10,
        "knn5_min>=0.15": knn_min >= 0.15,
        "mut_gl & knn5_m>=0.15": mut_nn_global & (knn_mean >= 0.15),
        "mut_gl & knn5_m>=0.20": mut_nn_global & (knn_mean >= 0.20),
        "mut_gl & 2nd_m>=0.35": mut_nn_global & (bridge_2nd_mean >= 0.35),
        "mut_gl & 2nd_min>=0.25": mut_nn_global & (bridge_2nd_min >= 0.25),
        "mut_gl & mid>=0.25": mut_nn_global & (mid_overlap >= 0.25),
        "mut_gl & mid>=0.35": mut_nn_global & (mid_overlap >= 0.35),
        "knn5_m>=0.15 & db<1.0": (knn_mean >= 0.15) & (db_ratio < 1.0),
        "knn5_m>=0.20 & db<1.0": (knn_mean >= 0.20) & (db_ratio < 1.0),
        "2nd_m>=0.35 & knn5_m>=0.15": (bridge_2nd_mean >= 0.35) & (knn_mean >= 0.15),
    }
    return {k: score_mask(v) for k, v in crit.items()}, (nov_img_has_sib / max(nov_img_tot, 1), int(gt_pairs.sum()), M)


def main():
    root = Path(r"D:\gcd-hosts\Ke_hoach_y_tuong_1_2\v8f\runs_r8\kaggle")
    sets = ("air", "cars", "cub")
    seeds = (0, 1, 2)
    all_res = {t: [] for t in sets}
    meta = {t: [] for t in sets}
    for t in sets:
        for s in seeds:
            p = root / f"v8f_{t}_s{s}_100ep_bacon" / "final_features.npz"
            r, m = analyze_run(p, seed=s)
            all_res[t].append(r)
            meta[t].append(m)
            print(f"[OK] {t} s{s}: M={m[2]} gt_pairs={m[1]} nov_img_with_sib={m[0]*100:.1f}%", flush=True)

    keys = list(all_res["air"][0].keys())
    print("\n=== B4 SIBLING MASK SUMMARY (mean over 3 seeds; bar: Prec >= 70% on ALL 3 sets & Rec >= 20% on ALL 3 sets) ===")
    print(f"{'criterion':28s} | {'Air P / R':>13s} | {'Cars P / R':>13s} | {'CUB P / R':>13s} | {'PASS?'}")
    print("-" * 86)
    rows = []
    for k in keys:
        vals = {}
        for t in sets:
            ps = [r[k][0] for r in all_res[t] if not np.isnan(r[k][0])]
            rs = [r[k][1] for r in all_res[t]]
            vals[t] = (float(np.mean(ps)) * 100 if ps else float("nan"), float(np.mean(rs)) * 100)
        ok = all(vals[t][0] >= 70.0 and vals[t][1] >= 20.0 for t in sets)
        rows.append((k, vals, ok))
        print(f"{k:28s} | {vals['air'][0]:5.1f} / {vals['air'][1]:5.1f} | {vals['cars'][0]:5.1f} / {vals['cars'][1]:5.1f} | {vals['cub'][0]:5.1f} / {vals['cub'][1]:5.1f} | {'PASS' if ok else 'no'}")

    # Save markdown summary
    out = HERE / "b4_sibling_mask.md"
    lines = ["# B4: Tìm mặt nạ tâm anh em không dùng nhãn (9 lượt `v8f_*_bacon`, `groups = K + 2(C - K)`)", "",
             "Ngưỡng đáng đưa vào train: **Precision >= 70%** và **Recall >= 20%** trên cả 3 tập (`air`, `cars`, `cub`).", "",
             "| Tiêu chí | Air Prec / Rec (%) | Cars Prec / Rec (%) | CUB Prec / Rec (%) | Đạt ngưỡng? |",
             "|---|---:|---:|---:|---|"]
    for k, vals, ok in rows:
        lines.append(f"| `{k}` | {vals['air'][0]:.1f} / {vals['air'][1]:.1f} | {vals['cars'][0]:.1f} / {vals['cars'][1]:.1f} | {vals['cub'][0]:.1f} / {vals['cub'][1]:.1f} | **{'PASS' if ok else 'no'}** |")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
