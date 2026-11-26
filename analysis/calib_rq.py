"""RQ1 (how many / which calibration images) and RQ3 (label-free calibration).

Protocol (all methods): for each draw, a subject's 3,000 test images are split at random into
a calibration pool (half A) and an evaluation set (half B). Calibration uses images from A only;
error is always measured on B. 200 draws per setting; results are averaged per subject, then
across the 15 subjects.

Usage: python calib_rq.py <results_dir> <out_dir>
"""
import json
import os
import sys

import numpy as np
from scipy import stats

from calib_common import ang_err, load_all

N_DRAW = 200
SEED = 0


# ---------- calibration methods ----------
def fit_offset(py, pp, gy, gp):
    dy, dp = (py - gy).mean(), (pp - gp).mean()
    return lambda y, p: (y - dy, p - dp)


def fit_affine(py, pp, gy, gp):
    ay, by = np.polyfit(py, gy, 1)
    ap, bp = np.polyfit(pp, gp, 1)
    return lambda y, p: (ay * y + by, ap * p + bp)


# ---------- sampling ----------
def targets_from_population(S, test):
    gy = np.concatenate([s["gy"] for k, s in enumerate(S) if k != test])
    gp = np.concatenate([s["gp"] for k, s in enumerate(S) if k != test])
    qy, qp = np.percentile(gy, [10, 50, 90]), np.percentile(gp, [10, 50, 90])
    grid = [(y, p) for p in qp for y in qy]          # 3 x 3, index 4 = centre
    order = {1: [4], 5: [0, 2, 4, 6, 8], 9: list(range(9))}
    return grid, order


def targeted_pick(rng, s, pool, grid, order, n_t, m, cand=30):
    picks = []
    for t in order[n_t]:
        ty, tp = grid[t]
        d = ang_err(s["gy"][pool], s["gp"][pool], ty, tp)
        near = pool[np.argsort(d)[:cand]]
        picks.extend(rng.choice(near, m, replace=False))
    return np.array(picks)


def evaluate(s, fit, cal, ev):
    if fit is None:
        y, p = s["py"][ev], s["pp"][ev]
    else:
        f = fit(s["py"][cal], s["pp"][cal], s["gy"][cal], s["gp"][cal])
        y, p = f(s["py"][ev], s["pp"][ev])
    return ang_err(y, p, s["gy"][ev], s["gp"][ev]).mean()


def run(S, out_dir, tag):
    rng = np.random.default_rng(SEED)
    n_sub = len(S)
    ks_random = [1, 3, 5, 9, 15, 30, 60]
    ks_affine = [5, 9, 15, 30, 60]
    targeted = [(1, 1), (5, 1), (9, 1), (9, 2), (9, 3)]          # (n_targets, images per target)
    ns_free = [20, 50, 100, 200, 500, 1500]

    res = {"none": np.zeros(n_sub), "oracle_offset": np.zeros(n_sub)}
    for k in ks_random:
        res[f"offset_random_k{k}"] = np.zeros(n_sub)
    for k in ks_affine:
        res[f"affine_random_k{k}"] = np.zeros(n_sub)
    for nt, m in targeted:
        res[f"offset_target_{nt}x{m}"] = np.zeros(n_sub)
        res[f"affine_target_{nt}x{m}"] = np.zeros(n_sub)
    for n in ns_free:
        res[f"labelfree_n{n}"] = np.zeros(n_sub)
        res[f"labelfree_pitchonly_n{n}"] = np.zeros(n_sub)

    gaze_mean_dev = []
    for i, s in enumerate(S):
        N = len(s["gy"])
        grid, order = targets_from_population(S, i)
        prior_y = np.concatenate([t["gy"] for k, t in enumerate(S) if k != i]).mean()
        prior_p = np.concatenate([t["gp"] for k, t in enumerate(S) if k != i]).mean()
        gaze_mean_dev.append([s["gy"].mean() - prior_y, s["gp"].mean() - prior_p])
        acc = {k: [] for k in res}
        for _ in range(N_DRAW):
            perm = rng.permutation(N)
            A, B = perm[: N // 2], perm[N // 2:]
            acc["none"].append(evaluate(s, None, None, B))
            acc["oracle_offset"].append(evaluate(s, fit_offset, B, B))      # offset from the eval set itself
            for k in ks_random:
                acc[f"offset_random_k{k}"].append(evaluate(s, fit_offset, A[:k], B))
            for k in ks_affine:
                acc[f"affine_random_k{k}"].append(evaluate(s, fit_affine, A[:k], B))
            for nt, m in targeted:
                cal = targeted_pick(rng, s, A, grid, order, nt, m)
                acc[f"offset_target_{nt}x{m}"].append(evaluate(s, fit_offset, cal, B))
                if nt * m >= 5:
                    acc[f"affine_target_{nt}x{m}"].append(evaluate(s, fit_affine, cal, B))
            for n in ns_free:
                u = A[:n]                                                   # unlabeled: predictions only
                dy, dp = s["py"][u].mean() - prior_y, s["pp"][u].mean() - prior_p
                y, p = s["py"][B] - dy, s["pp"][B] - dp
                acc[f"labelfree_n{n}"].append(ang_err(y, p, s["gy"][B], s["gp"][B]).mean())
                acc[f"labelfree_pitchonly_n{n}"].append(
                    ang_err(s["py"][B], p, s["gy"][B], s["gp"][B]).mean())
        for k, v in acc.items():
            res[k][i] = np.mean(v) if v else np.nan

    base = res["none"]
    summary = {}
    for k, v in res.items():
        if np.all(np.isnan(v)):
            continue
        d = v - base
        entry = {"mean": float(np.mean(v)), "per_subject": [round(float(x), 3) for x in v]}
        if k != "none":
            entry.update({
                "change_pct": float(100 * (np.mean(v) - np.mean(base)) / np.mean(base)),
                "n_improved": int((d < 0).sum()),
                "wilcoxon_p_vs_none": float(stats.wilcoxon(v, base).pvalue),
            })
        summary[k] = entry
    summary["_gaze_mean_deviation_from_prior"] = [[round(a, 2), round(b, 2)] for a, b in gaze_mean_dev]

    # label-free vs labelled random offset: equivalent k (interpolated on the mean curve)
    ks = np.array(ks_random)
    curve = np.array([summary[f"offset_random_k{k}"]["mean"] for k in ks])
    eq = {}
    for n in ns_free:
        e = summary[f"labelfree_n{n}"]["mean"]
        if e >= curve[0]:
            eq[n] = "< 1"
        elif e <= curve[-1]:
            eq[n] = "> 60"
        else:
            j = np.where(curve <= e)[0][0]
            k0, k1, c0, c1 = ks[j - 1], ks[j], curve[j - 1], curve[j]
            eq[n] = round(float(np.exp(np.log(k0) + (np.log(k1) - np.log(k0)) * (c0 - e) / (c0 - c1))), 1)
    summary["_labelfree_equivalent_labelled_k"] = eq

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"calibration_rq1_rq3_{tag}.json"), "w") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    return summary


def plot(summary, out_dir, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ks = [1, 3, 5, 9, 15, 30, 60]
    ax[0].plot(ks, [summary[f"offset_random_k{k}"]["mean"] for k in ks], "o-", label="offset, random")
    ka = [5, 9, 15, 30, 60]
    ax[0].plot(ka, [summary[f"affine_random_k{k}"]["mean"] for k in ka], "s-", label="slope+offset, random")
    tk = [(1, 1), (5, 1), (9, 1), (9, 2), (9, 3)]
    ax[0].plot([a * b for a, b in tk], [summary[f"offset_target_{a}x{b}"]["mean"] for a, b in tk], "^--",
               label="offset, fixed targets")
    tka = [(5, 1), (9, 1), (9, 2), (9, 3)]
    ax[0].plot([a * b for a, b in tka], [summary[f"affine_target_{a}x{b}"]["mean"] for a, b in tka], "v--",
               label="slope+offset, fixed targets")
    for key, ls, lab in [("none", ":", "no calibration"), ("oracle_offset", "-.", "ideal offset")]:
        ax[0].axhline(summary[key]["mean"], ls=ls, c="gray")
        ax[0].text(1, summary[key]["mean"], lab, va="bottom", ha="left", fontsize=8, color="gray")
    ax[0].set_xscale("log"); ax[0].set_xticks(ks); ax[0].set_xticklabels(ks)
    ax[0].set_xlabel("labelled calibration images k"); ax[0].set_ylabel("mean angular error (°)")
    ax[0].set_title("RQ1: how many / which images"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)

    ns = [20, 50, 100, 200, 500, 1500]
    ax[1].plot(ns, [summary[f"labelfree_n{n}"]["mean"] for n in ns], "o-", label="label-free, yaw+pitch")
    ax[1].plot(ns, [summary[f"labelfree_pitchonly_n{n}"]["mean"] for n in ns], "s-", label="label-free, pitch only")
    for key, ls, lab in [("none", ":", "no calibration"), ("offset_random_k9", "--", "9 labelled images"),
                         ("oracle_offset", "-.", "ideal offset")]:
        ax[1].axhline(summary[key]["mean"], ls=ls, c="gray")
        ax[1].text(20, summary[key]["mean"], lab, va="bottom", ha="left", fontsize=8, color="gray")
    ax[1].set_xscale("log"); ax[1].set_xticks(ns); ax[1].set_xticklabels(ns)
    ax[1].set_xlabel("unlabelled images used n"); ax[1].set_title("RQ3: label-free calibration")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"calibration_rq1_rq3_{tag}.png"), dpi=150)


if __name__ == "__main__":
    root, out = sys.argv[1], sys.argv[2]
    for v in ("B", "C"):
        s = run(load_all(root, v), out, v)
        if v == "B":
            plot(s, out, v)
