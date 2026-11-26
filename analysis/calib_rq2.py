"""RQ2: is a person's offset stable across recording days?

Day of each image comes from the GazeHub label `Origin` column (dayXX/xxxx.jpg), extracted on Kaggle
into mpii_day_rle.json (run-length encoded, label order = prediction idx order).

Analyses (B, predictions averaged over epochs 10-12):
1. Variance decomposition of the pitch / yaw bias: between subjects vs between days within a subject.
2. Calibration with k = 9 images from one day, evaluated (a) on the other images of the same day and
   (b) on all images of the other days. 200 draws per (subject, calibration day).
3. Offset from the first recording day only, evaluated on each later day (stability over time).

Usage: python calib_rq2.py <results_dir> <mpii_day_rle.json> <out_dir>
"""
import json
import os
import sys

import numpy as np
from scipy import stats

from calib_common import ang_err, load_all

K, N_DRAW, MIN_DAY = 9, 200, 30


def expand(rle):
    return np.array([d for d, c in rle for _ in range(c)])


def main(root, rle_path, out_dir):
    rle = json.load(open(rle_path))
    persons = sorted(rle)
    S = load_all(root, "B")
    rng = np.random.default_rng(0)
    out = {"per_subject": {}}
    between_p, within_p, within_y = [], [], []
    same_all, cross_all, none_all, first_rows = [], [], [], []
    for i, (s, person) in enumerate(zip(S, persons)):
        day = expand(rle[person])
        assert len(day) == len(s["gy"]), (person, len(day), len(s["gy"]))
        day = day[s["idx"]]
        ey, ep = s["py"] - s["gy"], s["pp"] - s["gp"]
        days = [d for d in np.unique(day) if (day == d).sum() >= MIN_DAY]
        bias_p = {d: float(ep[day == d].mean()) for d in days}
        bias_y = {d: float(ey[day == d].mean()) for d in days}
        between_p.append(ep.mean())
        within_p.append(np.std(list(bias_p.values()), ddof=1) if len(days) > 1 else np.nan)
        within_y.append(np.std(list(bias_y.values()), ddof=1) if len(days) > 1 else np.nan)

        same, cross, none = [], [], []
        for d in days:
            idx_d, idx_o = np.where(day == d)[0], np.where(day != d)[0]
            for _ in range(N_DRAW // len(days) + 1):
                c = rng.choice(idx_d, K, replace=False)
                rest_d = np.setdiff1d(idx_d, c)
                dy, dp = ey[c].mean(), ep[c].mean()
                same.append(ang_err(s["py"][rest_d] - dy, s["pp"][rest_d] - dp, s["gy"][rest_d], s["gp"][rest_d]).mean())
                cross.append(ang_err(s["py"][idx_o] - dy, s["pp"][idx_o] - dp, s["gy"][idx_o], s["gp"][idx_o]).mean())
                none.append(ang_err(s["py"][idx_o], s["pp"][idx_o], s["gy"][idx_o], s["gp"][idx_o]).mean())
        same_all.append(np.mean(same)); cross_all.append(np.mean(cross)); none_all.append(np.mean(none))

        # first recording day -> later days (all first-day images used: the "registered profile" case)
        first = days[0]
        f = day == first
        dy, dp = ey[f].mean(), ep[f].mean()
        for j, d in enumerate(days[1:], start=1):
            g = day == d
            first_rows.append({
                "subject": person, "day_rank": j,
                "none": float(ang_err(s["py"][g], s["pp"][g], s["gy"][g], s["gp"][g]).mean()),
                "first_day_offset": float(ang_err(s["py"][g] - dy, s["pp"][g] - dp, s["gy"][g], s["gp"][g]).mean()),
                "same_day_offset": float(ang_err(s["py"][g] - ey[g].mean(), s["pp"][g] - ep[g].mean(),
                                                 s["gy"][g], s["gp"][g]).mean())})
        out["per_subject"][person] = {
            "n_days": len(days), "n_images": int(len(day)),
            "pitch_bias_overall": round(float(ep.mean()), 2),
            "pitch_bias_by_day_sd": round(float(within_p[-1]), 2) if len(days) > 1 else None,
            "yaw_bias_by_day_sd": round(float(within_y[-1]), 2) if len(days) > 1 else None,
            "k9_same_day": round(same_all[-1], 3), "k9_cross_day": round(cross_all[-1], 3),
            "none_other_days": round(none_all[-1], 3)}

    same_all, cross_all, none_all = map(np.array, (same_all, cross_all, none_all))
    out["summary"] = {
        "pitch_bias_between_subject_sd": round(float(np.std(between_p, ddof=1)), 2),
        "pitch_bias_within_subject_between_day_sd_mean": round(float(np.nanmean(within_p)), 2),
        "yaw_bias_within_subject_between_day_sd_mean": round(float(np.nanmean(within_y)), 2),
        "k9_same_day_mean": round(float(same_all.mean()), 3),
        "k9_cross_day_mean": round(float(cross_all.mean()), 3),
        "none_mean": round(float(none_all.mean()), 3),
        "cross_minus_same": round(float((cross_all - same_all).mean()), 3),
        "cross_vs_same_wilcoxon_p": float(stats.wilcoxon(cross_all, same_all).pvalue),
        "cross_vs_none_wilcoxon_p": float(stats.wilcoxon(cross_all, none_all).pvalue),
        "cross_improved_n": int((cross_all < none_all).sum()),
    }
    fr = first_rows
    out["first_day_profile"] = {
        "n_subject_days": len(fr),
        "none": round(float(np.mean([r["none"] for r in fr])), 3),
        "first_day_offset": round(float(np.mean([r["first_day_offset"] for r in fr])), 3),
        "same_day_offset (ideal)": round(float(np.mean([r["same_day_offset"] for r in fr])), 3),
        "share_improved": round(float(np.mean([r["first_day_offset"] < r["none"] for r in fr])), 3),
        "spearman_dayrank_vs_gain": None,
    }
    gain = np.array([r["none"] - r["first_day_offset"] for r in fr]); rank = np.array([r["day_rank"] for r in fr])
    rho = stats.spearmanr(rank, gain)
    out["first_day_profile"]["spearman_dayrank_vs_gain"] = [round(float(rho.statistic), 3), round(float(rho.pvalue), 3)]
    out["first_day_rows"] = fr
    os.makedirs(out_dir, exist_ok=True)
    json.dump(out, open(os.path.join(out_dir, "calibration_rq2_B.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out["summary"], indent=1)); print(json.dumps(out["first_day_profile"], indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
