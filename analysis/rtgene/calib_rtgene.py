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
        S[int(s)] = dict(fold=fold, gy=gy[k][o], gp=gp[k][o], py=py[k][o], pp=pp[k][o], ts=ts[k][o],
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

# ---- 5. 診斷：中位數、誤差 vs 視線角度、偏差在 session 內隨時間的漂移 ----
diag = {}
bins = [0, 10, 20, 30, 45]
for s in sids:
    d = S[s]; e = ang(d["py"], d["pp"], d["gy"], d["gp"]); mag = np.hypot(d["gy"], d["gp"])
    ry, rp = d["py"] - d["gy"], d["pp"] - d["gp"]
    ch = np.array_split(np.arange(len(e)), 10)
    diag[s] = {"median": float(np.median(e)), "p90": float(np.percentile(e, 90)),
               "err_by_gaze_mag": {f"{a}-{b}": [float(e[(mag >= a) & (mag < b)].mean()) if ((mag >= a) & (mag < b)).any() else None,
                                                  int(((mag >= a) & (mag < b)).sum())] for a, b in zip(bins[:-1], bins[1:])},
               "gt_std": [float(d["gy"].std()), float(d["gp"].std())], "pred_std": [float(d["py"].std()), float(d["pp"].std())],
               "corr_pred_gt": [float(np.corrcoef(d["py"], d["gy"])[0, 1]), float(np.corrcoef(d["pp"], d["gp"])[0, 1])],
               "offset_drift_sd_10chunks": [float(np.std([ry[c].mean() for c in ch])), float(np.std([rp[c].mean() for c in ch]))]}
out["diagnostics"] = diag
out["summary"]["median_of_session_medians"] = float(np.median([diag[s]["median"] for s in sids]))
out["summary"]["mean_offset_drift_sd"] = {"yaw": float(np.mean([diag[s]["offset_drift_sd_10chunks"][0] for s in sids])),
                                          "pitch": float(np.mean([diag[s]["offset_drift_sd_10chunks"][1] for s in sids]))}

# ---- 6. 敏感度分析：排除標籤可疑的 session（預測與真值的 yaw 或 pitch 相關 < 0.5） ----
bad = [s for s in sids if min(diag[s]["corr_pred_gt"]) < 0.5]
good = [i for i, s in enumerate(sids) if s not in bad]
clean = {"excluded": bad, "n": len(good),
         "uncal_mean": float(np.mean([out["sessions"][sids[i]]["uncal"] for i in good])),
         "offset_sd": {"yaw": float(np.std([out["sessions"][sids[i]]["offset_yaw"] for i in good], ddof=1)),
                       "pitch": float(np.std([out["sessions"][sids[i]]["offset_pitch"] for i in good], ddof=1))},
         "mean_offset_drift_sd": {"yaw": float(np.mean([diag[sids[i]]["offset_drift_sd_10chunks"][0] for i in good])),
                                  "pitch": float(np.mean([diag[sids[i]]["offset_drift_sd_10chunks"][1] for i in good]))}}
for proto in ("random", "temporal"):
    base = [res[f"uncal_{proto}"][i] for i in good]
    clean[f"calib_{proto}"] = {"uncal": float(np.mean(base)), **{f"k{k}": summ(base, [res[proto][k][i] for i in good]) for k in KS}}
base = [out["sessions"][sids[i]]["uncal"] for i in good]
clean["labelfree_both"] = summ(base, [lf[i]["both"] for i in good])
out["summary_clean"] = clean
print("CLEAN", json.dumps(clean))

# ---- 7. s001/s003 是否為時間不同步？把標籤在時間上平移 τ，找預測與標籤相關最高的 τ ----
def lag_scan(d, taus):
    ts = d["ts"]; r = []
    for tau in taus:
        gy = np.interp(ts + tau, ts, d["gy"]); gp = np.interp(ts + tau, ts, d["gp"])
        ok = (ts + tau >= ts[0]) & (ts + tau <= ts[-1])
        if ok.sum() < 0.5 * len(ts): r.append((np.nan, np.nan)); continue
        r.append((float(np.corrcoef(d["py"][ok], gy[ok])[0, 1]), float(np.corrcoef(d["pp"][ok], gp[ok])[0, 1])))
    return np.array(r)
taus = np.round(np.arange(-30, 30.01, 0.1), 2)
def best(m):
    return int(np.nanargmax(m)) if np.isfinite(m).any() else len(m) // 2
lag = {}
for s in sids:
    d = S[s]; r = lag_scan(d, taus); m = r.mean(1); b = best(m)
    entry = {"r_at_0": r[len(taus) // 2].round(3).tolist(), "best_tau_s": float(taus[b]), "r_at_best": r[b].round(3).tolist(),
             "duration_s": float(d["ts"][-1] - d["ts"][0]),
             "r_swap_axes": [float(np.corrcoef(d["py"], d["gp"])[0, 1]), float(np.corrcoef(d["pp"], d["gy"])[0, 1])]}
    if s in bad:
        # 分段（每 1/4）各自找最佳 τ：若是固定延遲，各段的 τ 應該一致
        q = np.array_split(np.arange(len(d["ts"])), 4); seg = []
        for c in q:
            dd = {k: (v[c] if isinstance(v, np.ndarray) else v) for k, v in d.items()}
            rr = lag_scan(dd, taus); bb = best(rr.mean(1)); seg.append([float(taus[bb]), rr[bb].round(3).tolist()])
        entry["per_quarter_best"] = seg
        # 以最佳 τ 重新對齊後的誤差與 9 張校正（時間序）
        gy = np.interp(d["ts"] + taus[b], d["ts"], d["gy"]); gp = np.interp(d["ts"] + taus[b], d["ts"], d["gp"])
        e = ang(d["py"], d["pp"], gy, gp); entry["uncal_realigned"] = float(e.mean())
        ry, rp = (d["py"] - gy).mean(), (d["pp"] - gp).mean()
        entry["oracle_offset_realigned"] = float(ang(d["py"] - ry, d["pp"] - rp, gy, gp).mean())
    lag[s] = entry
out["lag_scan"] = lag
print("LAG", json.dumps({s: {k: v for k, v in lag[s].items()} for s in sids}))

# ---- 8. Bootstrap 95% 信賴區間（對 session 重抽樣 10,000 次） ----
B = 10000; brng = np.random.default_rng(7)
def boot(idx_pool):
    oyv = np.array([out["sessions"][sids[i]]["offset_yaw"] for i in idx_pool]); opv = np.array([out["sessions"][sids[i]]["offset_pitch"] for i in idx_pool])
    u_r = np.array([res["uncal_random"][i] for i in idx_pool]); k9_r = np.array([res["random"][9][i] for i in idx_pool])
    u_t = np.array([res["uncal_temporal"][i] for i in idx_pool]); k9_t = np.array([res["temporal"][9][i] for i in idx_pool])
    u_l = np.array([out["sessions"][sids[i]]["uncal"] for i in idx_pool]); l_b = np.array([lf[i]["both"] for i in idx_pool])
    stats = {"sd_yaw": [], "sd_pitch": [], "sd_ratio_yaw_over_pitch": [], "k9_random_pct": [], "k9_temporal_pct": [], "labelfree_pct": [], "k9_random_minus_temporal_pct": []}
    n = len(idx_pool)
    for _ in range(B):
        j = brng.integers(0, n, n)
        sy, sp = oyv[j].std(ddof=1), opv[j].std(ddof=1)
        a = (k9_r[j].mean() / u_r[j].mean() - 1) * 100; t = (k9_t[j].mean() / u_t[j].mean() - 1) * 100
        stats["sd_yaw"].append(sy); stats["sd_pitch"].append(sp); stats["sd_ratio_yaw_over_pitch"].append(sy / sp)
        stats["k9_random_pct"].append(a); stats["k9_temporal_pct"].append(t); stats["k9_random_minus_temporal_pct"].append(a - t)
        stats["labelfree_pct"].append((l_b[j].mean() / u_l[j].mean() - 1) * 100)
    point = {"sd_yaw": oyv.std(ddof=1), "sd_pitch": opv.std(ddof=1), "sd_ratio_yaw_over_pitch": oyv.std(ddof=1) / opv.std(ddof=1),
             "k9_random_pct": (k9_r.mean() / u_r.mean() - 1) * 100, "k9_temporal_pct": (k9_t.mean() / u_t.mean() - 1) * 100,
             "labelfree_pct": (l_b.mean() / u_l.mean() - 1) * 100}
    point["k9_random_minus_temporal_pct"] = point["k9_random_pct"] - point["k9_temporal_pct"]
    return {k: {"point": float(point[k]), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]} for k, v in stats.items()}
out["bootstrap"] = {"clean": boot(good) if len(good) > 2 else None, "all": boot(list(range(len(sids))))}
# MPII 對照值：yaw 偏移 SD 1.93°（還原翻轉後）、0.28°（混算）；檢查 RT-GENE 的 CI 是否涵蓋
print("BOOT", json.dumps(out["bootstrap"]))

# ---- 9. 斜率＋偏移校正（每軸線性 真值 = a·預測 + b，與 MPII 的 calib_rq.py 相同；對照只扣偏移） ----
def calib_slope(d, A, Bh, k):
    errs = []
    for _ in range(DRAWS):
        c = rng.choice(A, min(k, len(A)), replace=False)
        ay = np.polyfit(d["py"][c], d["gy"][c], 1); ap = np.polyfit(d["pp"][c], d["gp"][c], 1)   # 與 MPII 相同：真值 = a·預測 + b
        errs.append(ang(ay[0] * d["py"][Bh] + ay[1], ap[0] * d["pp"][Bh] + ap[1], d["gy"][Bh], d["gp"][Bh]).mean())
    return float(np.mean(errs))
SK = [9, 30, 100]; slope_res = {k: [] for k in SK}; slope_full = []
for s in sids:
    d = S[s]; n = len(d["gy"]); perm = np.random.default_rng(s).permutation(n); A, Bh = perm[: n // 2], perm[n // 2:]
    for k in SK: slope_res[k].append(calib_slope(d, A, Bh, k))
    ay = np.polyfit(d["gy"], d["py"], 1); ap = np.polyfit(d["gp"], d["pp"], 1); slope_full.append([float(ay[0]), float(ap[0])])
def slope_summary(idx):
    o = {}
    for k in SK:
        off = [res["random"][k][i] for i in idx] if k in res["random"] else None
        sl = [slope_res[k][i] for i in idx]
        o[f"k{k}"] = {"offset": float(np.mean(off)) if off else None, "slope_offset": float(np.mean(sl)),
                      "slope_better": int((np.array(sl) < np.array(off)).sum()) if off else None, "of": len(idx),
                      "p": (lambda a, b: (float(wilcoxon(a, b).pvalue) if a else None))(sl, off) if off else None}
    sf = np.array([slope_full[i] for i in idx]); o["fitted_slope_mean"] = sf.mean(0).round(3).tolist(); o["fitted_slope_sd"] = sf.std(0).round(3).tolist()
    return o
out["slope_calib"] = {"clean": slope_summary(good), "all": slope_summary(list(range(len(sids))))}
print("SLOPE", json.dumps(out["slope_calib"]))
json.dump(out, open(f"{WORK}/rtgene_calibration.json", "w"), indent=1)
print(json.dumps(out["summary"], indent=1)); print(json.dumps(cross, indent=1))
for s in sids:
    v = out["sessions"][s]; g = out["diagnostics"][s]
    print(s, f'{v["uncal"]:.2f} med {g["median"]:.2f}  off y {v["offset_yaw"]:+.2f} p {v["offset_pitch"]:+.2f}  r {g["corr_pred_gt"][0]:.2f}/{g["corr_pred_gt"][1]:.2f}  drift {g["offset_drift_sd_10chunks"][0]:.2f}/{g["offset_drift_sd_10chunks"][1]:.2f}  bymag', {k: (round(x[0],1) if x[0] else None, x[1]) for k, x in g["err_by_gaze_mag"].items()})
