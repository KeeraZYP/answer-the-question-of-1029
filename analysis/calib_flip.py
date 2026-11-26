"""Flip-aware analysis. GazeHub flips the face image and negates yaw for 'right' samples (half of each
person's evaluation subset). A person-specific yaw offset b then appears as +b in the unflipped half and
-b in the flipped half, cancelling in the overall mean.
"""
import numpy as np
from scipy import stats
from calib_common import ang_err

def flip_analysis(S, eyes, n_draw=200, k=9, seed=0):
    rng = np.random.default_rng(seed)
    rows, res = [], {"none": [], "offset_k9": [], "flipaware_k9": [], "oracle": [], "oracle_flipaware": []}
    for s, eye in zip(S, eyes):
        eye = np.asarray(eye)[s["idx"]]
        R = eye == "right"
        ey, ep = s["py"] - s["gy"], s["pp"] - s["gp"]
        rows.append({"yaw_bias_left": float(ey[~R].mean()), "yaw_bias_right": float(ey[R].mean()),
                     "pitch_bias_left": float(ep[~R].mean()), "pitch_bias_right": float(ep[R].mean()),
                     "n_right": int(R.sum())})
        sgn = np.where(R, -1.0, 1.0)                      # yaw offset in "unflipped" coordinates
        N = len(ey); acc = {k_: [] for k_ in res}
        for _ in range(n_draw):
            perm = rng.permutation(N); A, B = perm[:N // 2], perm[N // 2:]; c = A[:k]
            e = lambda y, p: ang_err(y, p, s["gy"][B], s["gp"][B]).mean()
            acc["none"].append(e(s["py"][B], s["pp"][B]))
            acc["offset_k9"].append(e(s["py"][B] - ey[c].mean(), s["pp"][B] - ep[c].mean()))
            by = (sgn[c] * ey[c]).mean()
            acc["flipaware_k9"].append(e(s["py"][B] - sgn[B] * by, s["pp"][B] - ep[c].mean()))
            acc["oracle"].append(e(s["py"][B] - ey[B].mean(), s["pp"][B] - ep[B].mean()))
            byo = (sgn[B] * ey[B]).mean()
            acc["oracle_flipaware"].append(e(s["py"][B] - sgn[B] * byo, s["pp"][B] - ep[B].mean()))
        for k_ in res: res[k_].append(float(np.mean(acc[k_])))
    yl = np.array([r["yaw_bias_left"] for r in rows]); yr = np.array([r["yaw_bias_right"] for r in rows])
    out = {"per_subject": rows,
           "corr_yaw_bias_left_vs_right": [round(float(x), 3) for x in stats.pearsonr(yl, yr)],
           "yaw_offset_unflipped_sd": round(float(np.std((yl - yr) / 2, ddof=1)), 2),
           "yaw_common_bias_mean": round(float(((yl + yr) / 2).mean()), 2),
           "means": {k_: round(float(np.mean(v)), 3) for k_, v in res.items()},
           "flipaware_vs_offset_wilcoxon_p": float(stats.wilcoxon(res["flipaware_k9"], res["offset_k9"]).pvalue),
           "flipaware_better_n": int((np.array(res["flipaware_k9"]) < np.array(res["offset_k9"])).sum()),
           "per_subject_errors": {k_: [round(x, 3) for x in v] for k_, v in res.items()}}
    return out
