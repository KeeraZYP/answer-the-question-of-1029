# 實驗 4：翻轉因果實驗（RT-GENE）＋ 實驗 5：跨資料集校正（MPII ↔ RT-GENE）
import os, sys, glob, json, time, subprocess, importlib.util
import numpy as np, torch, torch.nn as nn, torchvision
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageOps
INPUT, WORK = "/kaggle/input", "/kaggle/working"
DEV = "cuda"; NGPU = torch.cuda.device_count()
if not os.path.exists("/tmp/L2CS-Net"):
    subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/Ahmednull/L2CS-Net.git", "/tmp/L2CS-Net"], check=True)
spec = importlib.util.spec_from_file_location("m", "/tmp/L2CS-Net/l2cs/model.py"); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
IDX = torch.arange(28, dtype=torch.float32, device=DEV)
rng = np.random.default_rng(2026); OUT = {}

# ---------- 資料 ----------
os.makedirs("/tmp/rt", exist_ok=True)
for t in sorted(glob.glob(f"{INPUT}/**/rtgene_s*.tar", recursive=True)):
    if not os.path.exists(f"/tmp/rt/{os.path.basename(t)[7:11]}"):
        subprocess.run(["tar", "-xf", t, "-C", "/tmp/rt"], check=True)
    subprocess.run(["cp", t.replace(".tar", "_labels.csv"), "/tmp/rt/"], check=True)
mp = glob.glob(f"{INPUT}/**/MPIIFaceGaze_processed.tar", recursive=True)
if mp and not os.path.exists("/tmp/mpii/MPIIFaceGaze"):
    os.makedirs("/tmp/mpii", exist_ok=True); subprocess.run(["tar", "-xf", mp[0], "-C", "/tmp/mpii"], check=True)
print("data ready; MPII:", bool(mp), flush=True)

PERSON = lambda s: {14: 2, 15: 5}.get(s, s)
SESS = sorted(int(os.path.basename(p)[8:11]) for p in glob.glob("/tmp/rt/rtgene_s*_labels.csv"))
PERSONS = sorted({PERSON(s) for s in SESS})
BAD = {1, 3}                                     # 標籤不可用的 session（見 rtgene-calib 的相關與平移分析）

def rt_items(s):                                 # (路徑, yaw°, pitch°, 時間)，依時間排序；與訓練相同的 ±42° 過濾
    a = np.loadtxt(f"/tmp/rt/rtgene_s{s:03d}_labels.csv", delimiter=",", skiprows=1, ndmin=2)
    a = a[np.argsort(a[:, 5])]; g = np.degrees(a[:, 3:5])
    k = (np.abs(g) <= 42).all(1)
    return [f"/tmp/rt/s{s:03d}/face_{int(q):06d}.jpg" for q in a[k, 0]], g[k, 0], g[k, 1], a[k, 5]

class Imgs(Dataset):
    def __init__(self, paths, size, flip=None):
        self.p, self.flip = paths, flip if flip is not None else np.zeros(len(paths), bool)
        self.t = torchvision.transforms.Compose([torchvision.transforms.Resize(size), torchvision.transforms.ToTensor(),
                 torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    def __len__(self): return len(self.p)
    def __getitem__(self, i):
        with Image.open(self.p[i]) as im:
            im = im.convert("RGB")
            if self.flip[i]: im = ImageOps.mirror(im)
            return self.t(im)

def load_model(pt):
    m = mod.L2CS(torchvision.models.resnet.Bottleneck, [3, 4, 6, 3], 28)
    m.load_state_dict(torch.load(pt, map_location="cpu", weights_only=False)["model"]); m = m.to(DEV).eval()
    return nn.DataParallel(m) if NGPU > 1 else m

@torch.no_grad()
def predict(m, paths, size, flip=None):
    out = []
    for x in DataLoader(Imgs(paths, size, flip), batch_size=128, num_workers=4):
        with torch.autocast("cuda"):
            oy, op = m(x.to(DEV))
        f = lambda o: (torch.softmax(o.float(), 1) * IDX).sum(1) * 3 - 42
        out.append(torch.stack([f(oy), f(op)], 1).cpu())
    return torch.cat(out).numpy()

def to_vec(y, p):
    y, p = np.radians(y), np.radians(p)
    return np.stack([-np.cos(p) * np.sin(y), -np.sin(p), -np.cos(p) * np.cos(y)], -1)
def ang(py, pp, gy, gp): return np.degrees(np.arccos(np.clip((to_vec(py, pp) * to_vec(gy, gp)).sum(-1), -1, 1)))

def calib(py, pp, gy, gp, k, sign=None, slope=False, draws=200):
    # 隨機兩半：A 半抽 k 張校正、B 半評估。sign：翻轉樣本 = −1（考慮翻轉時 yaw 偏移取負號）
    n = len(gy); sign = np.ones(n) if sign is None else sign; errs = []
    for _ in range(draws):
        perm = rng.permutation(n); A, Bh = perm[: n // 2], perm[n // 2:]; c = rng.choice(A, k, replace=False)
        if slope:
            ay = np.polyfit(py[c], gy[c], 1); ap = np.polyfit(pp[c], gp[c], 1)      # 真值 = a·預測 + b（同 MPII）
            cy, cp = ay[0] * py[Bh] + ay[1], ap[0] * pp[Bh] + ap[1]
        else:
            by = (sign[c] * (py[c] - gy[c])).mean(); bp = (pp[c] - gp[c]).mean()
            cy, cp = py[Bh] - sign[Bh] * by, pp[Bh] - bp
        errs.append(ang(cy, cp, gy[Bh], gp[Bh]).mean())
    return float(np.mean(errs))

def wil(a, b):
    from scipy.stats import wilcoxon
    try: return float(wilcoxon(a, b).pvalue)
    except Exception: return None

# ============ 實驗 4：翻轉因果實驗 ============
# 模仿 GazeHub：每個 session 時間上的後半段影像水平翻轉、yaw 標籤取負號，模型不變。
t0 = time.time(); rows = {}
for fold in range(3):
    pt = glob.glob(f"{INPUT}/**/rtgene_fold{fold}_B.pt", recursive=True)[0]; m = load_model(pt)
    for s in [s for s in SESS if PERSON(s) in PERSONS[fold::3]]:
        P, gy, gp, ts = rt_items(s); n = len(P); fl = np.arange(n) >= n // 2
        orig = predict(m, P, 224); flp = predict(m, [P[i] for i in np.where(fl)[0]], 224, np.ones(fl.sum(), bool))
        rows[s] = dict(gy=gy, gp=gp, orig=orig, flp=flp, fl=fl)
    del m; torch.cuda.empty_cache()
print(f"flip inference {time.time()-t0:.0f}s", flush=True)

def flip_summary(ss):
    r = {"n_sessions": len(ss)}
    off_true, off_mix, off_h1, off_h2f, pitch = [], [], [], [], []
    base, base_u, naive9, aware9, naive30, aware30, unf9 = [], [], [], [], [], [], []
    for s in ss:
        d = rows[s]; fl = d["fl"]
        ry = d["orig"][:, 0] - d["gy"]; off_true.append(ry.mean()); pitch.append((d["orig"][:, 1] - d["gp"]).mean())
        # GazeHub 式資料：前半原圖、後半翻轉（標籤 yaw 取負）
        py = d["orig"][:, 0].copy(); pp = d["orig"][:, 1].copy(); gy = d["gy"].copy()
        py[fl], pp[fl] = d["flp"][:, 0], d["flp"][:, 1]; gy[fl] = -gy[fl]
        res = py - gy; off_mix.append(res.mean()); off_h1.append(res[~fl].mean()); off_h2f.append(res[fl].mean())
        sign = np.where(fl, -1.0, 1.0)
        base.append(ang(py, pp, gy, d["gp"]).mean()); base_u.append(ang(d["orig"][:, 0], d["orig"][:, 1], d["gy"], d["gp"]).mean())
        naive9.append(calib(py, pp, gy, d["gp"], 9)); aware9.append(calib(py, pp, gy, d["gp"], 9, sign))
        naive30.append(calib(py, pp, gy, d["gp"], 30)); aware30.append(calib(py, pp, gy, d["gp"], 30, sign))
        unf9.append(calib(d["orig"][:, 0], d["orig"][:, 1], d["gy"], d["gp"], 9))
    sd = lambda x: float(np.std(x, ddof=1))
    r.update({"yaw_offset_sd_unflipped": sd(off_true), "yaw_offset_sd_mixed_like_gazehub": sd(off_mix),
              "pitch_offset_sd": sd(pitch), "corr_half1_vs_flipped_half2": float(np.corrcoef(off_h1, off_h2f)[0, 1]),
              "model_asymmetry_mean": float(np.mean((np.array(off_h1) + np.array(off_h2f)) / 2)),
              "ratio_unflipped": sd(off_true) / sd(pitch), "ratio_mixed": sd(off_mix) / sd(pitch),
              "uncal_mixed": float(np.mean(base)), "uncal_unflipped": float(np.mean(base_u)), "naive_k9": float(np.mean(naive9)), "flipaware_k9": float(np.mean(aware9)),
              "naive_k30": float(np.mean(naive30)), "flipaware_k30": float(np.mean(aware30)),
              "aware_better_k9": int((np.array(aware9) < np.array(naive9)).sum()), "p_k9": wil(aware9, naive9),
              "unflipped_data_k9": float(np.mean(unf9))})
    return r
clean = [s for s in rows if s not in BAD]
OUT["flip"] = {"clean": flip_summary(clean), "all": flip_summary(sorted(rows))}
print("FLIP", json.dumps(OUT["flip"]), flush=True)

# ============ 實驗 5：跨資料集校正 ============
def xsummary(sess_preds, flips=None):
    # sess_preds: {id: (py, pp, gy, gp)}；回傳不校正、k 張偏移校正、斜率＋偏移、考慮翻轉（MPII）
    res = {"uncal": [], "k5": [], "k9": [], "k30": [], "slope_k30": []}
    if flips: res.update({"aware_k9": [], "aware_k30": []})
    offy, offp = [], []
    for sid, (py, pp, gy, gp) in sess_preds.items():
        res["uncal"].append(ang(py, pp, gy, gp).mean())
        for k in (5, 9, 30): res[f"k{k}"].append(calib(py, pp, gy, gp, k, draws=100))
        res["slope_k30"].append(calib(py, pp, gy, gp, 30, slope=True, draws=100))
        sg = None
        if flips:
            sg = np.where(flips[sid], -1.0, 1.0)
            res["aware_k9"].append(calib(py, pp, gy, gp, 9, sg, draws=100)); res["aware_k30"].append(calib(py, pp, gy, gp, 30, sg, draws=100))
        offy.append(((py - gy) * (sg if sg is not None else 1)).mean()); offp.append((pp - gp).mean())
    o = {k: float(np.mean(v)) for k, v in res.items()}
    o["k9_improved"] = int((np.array(res["k9"]) < np.array(res["uncal"])).sum()); o["n"] = len(res["uncal"])
    o["k9_p"] = wil(res["k9"], res["uncal"])
    if flips: o["aware_k9_improved"] = int((np.array(res["aware_k9"]) < np.array(res["uncal"])).sum()); o["aware_k9_p"] = wil(res["aware_k9"], res["uncal"])
    o["mean_offset"] = [float(np.mean(offy)), float(np.mean(offp))]; o["offset_sd"] = [float(np.std(offy, ddof=1)), float(np.std(offp, ddof=1))]
    o["per_session"] = {str(k): [round(res["uncal"][i], 2), round(res["k9"][i], 2)] for i, k in enumerate(sess_preds)}
    return o

def align_signs(allp, allg):
    # 兩個資料集的角度正負號定義可能不同：以相關係數的正負決定是否翻號（只改正負號，不做其他擬合）
    sg = [1 if np.corrcoef(allp[:, j], allg[:, j])[0, 1] >= 0 else -1 for j in (0, 1)]
    return sg, [float(np.corrcoef(allp[:, j], sg[j] * allg[:, j])[0, 1]) for j in (0, 1)]

# 5a：MPII 訓練的 B（輸入 448）→ RT-GENE 全部 session
mpt = sorted(glob.glob(f"{INPUT}/**/fold*_B.pt", recursive=True))
mpt = [p for p in mpt if "rtgene" not in p]
if mpt:
    m = load_model(mpt[0]); preds = {}
    for s in SESS:
        P, gy, gp, ts = rt_items(s); preds[s] = (predict(m, P, 448), gy, gp)
    del m; torch.cuda.empty_cache()
    cl = [s for s in SESS if s not in BAD]
    sg, r = align_signs(np.concatenate([preds[s][0] for s in cl]), np.column_stack([np.concatenate([preds[s][1] for s in cl]), np.concatenate([preds[s][2] for s in cl])]))
    sp = lambda ss: {s: (preds[s][0][:, 0], preds[s][0][:, 1], sg[0] * preds[s][1], sg[1] * preds[s][2]) for s in ss}
    OUT["mpii_to_rtgene"] = {"checkpoint": os.path.basename(mpt[0]), "sign": sg, "corr_after_sign": r,
                             "clean": xsummary(sp(cl)), "all": xsummary(sp(SESS))}
    print("M2R", json.dumps({k: (v if k not in ("clean", "all") else {kk: vv for kk, vv in v.items() if kk != "per_session"}) for k, v in OUT["mpii_to_rtgene"].items()}), flush=True)

# 5b：RT-GENE 訓練的 B（fold0，輸入 224）→ MPII 全部 15 人（GazeHub 翻轉樣本 → 也做考慮翻轉的校正）
if mp:
    m = load_model(glob.glob(f"{INPUT}/**/rtgene_fold0_B.pt", recursive=True)[0]); preds, flips = {}, {}
    D = "/tmp/mpii/MPIIFaceGaze"
    for lf in sorted(glob.glob(f"{D}/Label/*.label")):
        P, G, F = [], [], []
        for line in open(lf).read().strip().split("\n")[1:]:
            t = line.split(" "); yaw, pitch = np.degrees([float(x) for x in t[7].split(",")])
            if abs(yaw) <= 42 and abs(pitch) <= 42:
                P.append(f"{D}/Image/{t[0]}"); G.append((yaw, pitch)); F.append(t[4] == "right")
        G = np.array(G); pid = os.path.basename(lf)[:-6]
        preds[pid] = (predict(m, P, 224), G[:, 0], G[:, 1]); flips[pid] = np.array(F)
    del m
    ids = sorted(preds)
    sg, r = align_signs(np.concatenate([preds[i][0] for i in ids]), np.column_stack([np.concatenate([preds[i][1] for i in ids]), np.concatenate([preds[i][2] for i in ids])]))
    OUT["rtgene_to_mpii"] = {"checkpoint": "rtgene_fold0_B.pt", "sign": sg, "corr_after_sign": r,
        "all": xsummary({i: (preds[i][0][:, 0], preds[i][0][:, 1], sg[0] * preds[i][1], sg[1] * preds[i][2]) for i in ids}, flips)}
    print("R2M", json.dumps({k: (v if k != "all" else {kk: vv for kk, vv in v.items() if kk != "per_session"}) for k, v in OUT["rtgene_to_mpii"].items()}), flush=True)

json.dump(OUT, open(f"{WORK}/flip_xdata.json", "w"), indent=1)
print("✅ done", flush=True)
