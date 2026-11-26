"""Shared helpers for the personal-calibration analyses (RQ1, RQ3).

Predictions: foldXX_{B,C}_pred_ep{10,11,12}.csv, either flat in <root>/ (repo: results/runs/)
or in <root>/foldXX/ (Kaggle output layout)
Columns: idx, gt_yaw, gt_pitch, pred_yaw, pred_pitch, ang_err (degrees).
Per subject, predictions of the last 3 epochs are averaged before any analysis
(same convention as the earlier error-structure analysis: baseline B = 4.14 deg).
"""
import os
import numpy as np

EPOCHS = (10, 11, 12)
N_FOLD = 15


def to_vec(yaw_deg, pitch_deg):
    y, p = np.radians(yaw_deg), np.radians(pitch_deg)
    return np.stack([-np.cos(p) * np.sin(y), -np.sin(p), -np.cos(p) * np.cos(y)], -1)


def ang_err(py, pp, gy, gp):
    a, b = to_vec(py, pp), to_vec(gy, gp)
    c = np.clip((a * b).sum(-1), -1.0, 1.0)
    return np.degrees(np.arccos(c))


def load_subject(root, fold, variant="B"):
    preds = []
    for e in EPOCHS:
        name = f"fold{fold:02d}_{variant}_pred_ep{e}.csv"
        path = os.path.join(root, name)
        if not os.path.exists(path):
            path = os.path.join(root, f"fold{fold:02d}", name)
        d = np.loadtxt(path, delimiter=",", skiprows=1)
        d = d[np.argsort(d[:, 0])]
        preds.append(d)
    idx = preds[0][:, 0]
    for d in preds[1:]:
        assert np.array_equal(d[:, 0], idx), "epoch files not aligned"
    gt = preds[0][:, 1:3]
    pr = np.mean([d[:, 3:5] for d in preds], axis=0)
    return {"idx": idx.astype(int), "gy": gt[:, 0], "gp": gt[:, 1], "py": pr[:, 0], "pp": pr[:, 1]}


def load_all(root, variant="B"):
    return [load_subject(root, f, variant) for f in range(N_FOLD)]
