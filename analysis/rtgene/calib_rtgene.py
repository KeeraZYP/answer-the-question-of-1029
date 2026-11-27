# RT-GENE 個人校正分析（對照 MPIIFaceGaze 的 RQ1–RQ3）
import os, glob, json, numpy as np
from scipy.stats import wilcoxon
INPUT = os.environ.get("NB_INPUT", "/kaggle/input"); WORK = os.environ.get("NB_WORK", "/kaggle/working")
rng = np.random.default_rng(2026)
def to_vec(y, p):
    y, p = np.radians(y), np.radians(p)
    return np.stack([-np.cos(p) * np.sin(y), -np.sin(p), -np.cos(p) * np.cos(y)], -1)
def ang(py, pp, gy, gp):
    return np.degrees(np.arccos(np.clip((to_vec(py, pp) * to_vec(gy, gp)).sum(-1), -1, 1)))

# ---- 讀入：每個測試 session 的末三 epoch 平均預測 ----
S = {}
for fold in range(3):
    idx = glob.glob(f"{INPUT}/**/rtgene_fold{fold}_B_testindex.csv", recursive=True)
    preds = sorted(glob.glob(f"{INPUT}/**/rtgene_fold{fold}_B_pred_ep*.csv", recursive=True))
    if not idx or not preds: print("missing fold", fold); continue
    ti = np.loadtxt(idx[0], delimiter=",", skiprows=1, ndmin=2)
    P = [np.loadtxt(p, delimiter=",", skiprows=1, ndmin=2) for p in preds[-3:]]
    P = [p[np.argsort(p[:, 0])] for p in P]
    gy, gp = P[0][:, 1], P[0][:, 2]
    py, pp = np.mean([p[:, 3] for p in P], 0), np.mean([p[:, 4] for p in P], 0)
    sess, ts = ti[P[0][:, 0].astype(int), 1].astype(int), ti[P[0][:, 0].astype(int), 3]
    for s in np.unique(sess):
        k = sess == s; o = np.argsort(ts[k])
        S[int(s)] = dict(fold=fold, gy=gy[k][o], gp=gp[k][o], py=py[k][o], pp=pp[k][o],
                         per_epoch=[float(ang(p[k, 3], p[k, 4], p[k, 1], p[k, 2]).mean()) for p in P])
sids = sorted(S); print("sessions", sids)
out = {"sessions": {}, "summary": {}}

# ---- 1. 未校正誤差與個人偏差 ----
for s in sids:
    d = S[s]; e = ang(d["py"], d["pp"], d["gy"], d["gp"])
    ry, rp = d["py"] - d["gy"], d["pp"] - d["gp"]
    h = len(e) // 2
    out["sessions"][s] = {"n": len(e), "fold": d["fold"], "uncal": float(e.mean()),
        "uncal_mean_of_epochs": float(np.mean(d["per_epoch"])),
        "offset_yaw": float(ry.mean()), "offset_pitch": float(rp.mean()),
        "offset_yaw_half1": float(ry[:h].mean()), "offset_yaw_half2": float(ry[h:].mean()),
        "offset_pitch_half1": float(rp[:h].mean()), "offset_pitch_half2": float(rp[h:].mean())}
oy = np.array([out["sessions"][s]["offset_yaw"] for s in sids]); op = np.array([out["sessions"][s]["offset_pitch"] for s in sids])
out["summary"]["offset_sd_between_sessions"] = {"yaw": float(oy.std(ddof=1)), "pitch": float(op.std(ddof=1))}
out["summary"]["uncal_mean"] = float(np.mean([out["sessions"][s]["uncal"] for s in sids]))

# ---- 2. k 張校正：(a) 隨機兩半（同 MPII 協定）；(b) 時間序：前 20% 校正、後 50% 評估 ----
KS, DRAWS = [1, 5, 9, 30, 100], 200
def calib(d, cal_idx_pool, eval_idx, k):
    errs = []
    for _ in range(DRAWS):
        c = rng.choice(cal_idx_pool, min(k, len(cal_idx_pool)), replace=False)
        dy, dp = (d["py"][c] - d["gy"][c]).mean(), (d["pp"][c] - d["gp"][c]).mean()
        errs.append(ang(d["py"][eval_idx] - dy, d["pp"][eval_idx] - dp, d["gy"][eval_idx], d["gp"][eval_idx]).mean())
    return float(np.mean(errs))
res = {"random": {k: [] for k in KS}, "temporal": {k: [] for k in KS}, "uncal_random": [], "uncal_temporal": []}
for s in sids:
    d = S[s]; n = len(d["gy"]); perm = rng.permutation(n); A, B = perm[: n // 2], perm[n // 2:]
    TA, TB = np.arange(int(n * .2)), np.arange(n - n // 2, n)
    res["uncal_random"].append(float(ang(d["py"][B], d["pp"][B], d["gy"][B], d["gp"][B]).mean()))
    res["uncal_temporal"].append(float(ang(d["py"][TB], d["pp"][TB], d["gy"][TB], d["gp"][TB]).mean()))
    for k in KS:
        res["random"][k].append(calib(d, A, B, k)); res["temporal"][k].append(calib(d, TA, TB, k))
def summ(base, arr):
    base, arr = np.array(base), np.array(arr)
    try: p = float(wilcoxon(arr, base).pvalue)
    except Exception: p = None
    return {"mean": float(arr.mean()), "improved": int((arr < base).sum()), "of": len(arr), "wilcoxon_p": p}
for proto in ("random", "temporal"):
    base = res[f"uncal_{proto}"]
    out["summary"][f"calib_{proto}"] = {"uncal": float(np.mean(base)), **{f"k{k}": summ(base, res[proto][k]) for k in KS}}
out["per_session_calib"] = {s: {"uncal_random": res["uncal_random"][i], **{f"rand_k{k}": res["random"][k][i] for k in KS},
                                "uncal_temporal": res["uncal_temporal"][i], **{f"temp_k{k}": res["temporal"][k][i] for k in KS}}
                            for i, s in enumerate(sids)}

# ---- 3. 無標籤校正：平均預測 − 族群先驗（其他 session 的平均真值，留一） ----
lf = []; base = []
for s in sids:
    d = S[s]; others = [t for t in sids if t != s]
    prior_y = np.mean([S[t]["gy"].mean() for t in others]); prior_p = np.mean([S[t]["gp"].mean() for t in others])
    sh_y, sh_p = d["py"].mean() - prior_y, d["pp"].mean() - prior_p
    lf.append({"both": float(ang(d["py"] - sh_y, d["pp"] - sh_p, d["gy"], d["gp"]).mean()),
               "pitch_only": float(ang(d["py"], d["pp"] - sh_p, d["gy"], d["gp"]).mean())})
    base.append(out["sessions"][s]["uncal"])
out["summary"]["labelfree"] = {"uncal": float(np.mean(base)),
    "both": summ(base, [x["both"] for x in lf]), "pitch_only": summ(base, [x["pitch_only"] for x in lf])}

# ---- 4. 跨 session（同一人兩次錄製）：s002↔s014、s005↔s015 ----
cross = {}
for a, b in ((2, 14), (14, 2), (5, 15), (15, 5)):
    if a in S and b in S:
        da, db = S[a], S[b]
        dy, dp = (da["py"] - da["gy"]).mean(), (da["pp"] - da["gp"]).mean()
        own = (db["py"] - db["gy"]).mean(), (db["pp"] - db["gp"]).mean()
        cross[f"s{a:03d}->s{b:03d}"] = {"uncal": out["sessions"][b]["uncal"],
            "calib_from_other_session": float(ang(db["py"] - dy, db["pp"] - dp, db["gy"], db["gp"]).mean()),
            "calib_own_session_oracle": float(ang(db["py"] - own[0], db["pp"] - own[1], db["gy"], db["gp"]).mean()),
            "offset_src": [float(dy), float(dp)], "offset_dst": [float(own[0]), float(own[1])]}
out["cross_session"] = cross
json.dump(out, open(f"{WORK}/rtgene_calibration.json", "w"), indent=1)
print(json.dumps(out["summary"], indent=1)); print(json.dumps(cross, indent=1))
for s in sids:
    v = out["sessions"][s]; print(s, f'{v["uncal"]:.2f}  off y {v["offset_yaw"]:+.2f} p {v["offset_pitch"]:+.2f}')
