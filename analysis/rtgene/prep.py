# RT-GENE 前處理：串流下載所有有標籤的 sXXX_glasses.tar，只留 inpainted/face（224×224）＋ label_combined.txt
# 每個 session 輸出 rtgene_sXXX.tar（JPEG q95）與 rtgene_sXXX_labels.csv；已完成的 session 會跳過（可接續）
import os, re, io, json, glob, time, tarfile, shutil, requests, numpy as np
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
WORK, INPUT = "/kaggle/working", "/kaggle/input"
meta = requests.get("https://zenodo.org/api/records/2529036", timeout=60).json()
files = sorted([(f["key"], f["size"], f["links"]["self"]) for f in meta["files"]
                if re.fullmatch(r"s\d{3}_glasses\.tar", f["key"])])
print(len(files), "labeled sessions, total %.1f GB" % (sum(s for _, s, _ in files) / 1e9))
for k, s, _ in files: print(f"  {k}  {s/1e9:.2f} GB")

# 前一版輸出（若有）→ 複製過來，跳過已完成的 session
for p in glob.glob(f"{INPUT}/**/rtgene_s*_labels.csv", recursive=True):
    t = p.replace("_labels.csv", ".tar")
    if os.path.exists(t) and not os.path.exists(f"{WORK}/{os.path.basename(p)}"):
        shutil.copy(t, WORK); shutil.copy(p, WORK); print("reuse", os.path.basename(t))

LAB = re.compile(r"\s*(\d+),\s*\[([^\]]+)\],\s*\[([^\]]+)\],\s*([\d.]+)")
def process(key, size, url):
    sid = key.split("_")[0]
    if os.path.exists(f"{WORK}/rtgene_{sid}_labels.csv"): return sid, "skip"
    t0 = time.time(); faces, labels = {}, None
    for attempt in range(5):
        try:
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status(); r.raw.decode_content = True
                with tarfile.open(fileobj=r.raw, mode="r|") as tf:
                    for m in tf:
                        if not m.isfile(): continue
                        n = m.name
                        if "/inpainted/face/" in n and n.endswith(".png"):
                            seq = int(re.search(r"face_(\d+)_rgb", n).group(1))
                            im = Image.open(io.BytesIO(tf.extractfile(m).read())).convert("RGB")
                            b = io.BytesIO(); im.save(b, "JPEG", quality=95); faces[seq] = (b.getvalue(), im.size)
                        elif n.endswith("/label_combined.txt"):
                            labels = tf.extractfile(m).read().decode()
            break
        except Exception as e:
            print(f"  {sid} attempt {attempt+1} failed: {e}", flush=True); faces, labels = {}, None; time.sleep(30)
    assert labels is not None and faces, f"{sid} failed"
    rows = []
    for line in labels.splitlines():
        mm = LAB.match(line)
        if not mm: continue
        seq = int(mm.group(1)); hp = [float(x) for x in mm.group(2).split(",")]
        gz = [float(x) for x in mm.group(3).split(",")]
        if seq in faces: rows.append([seq, *hp, *gz, float(mm.group(4))])
    rows = np.array(rows)
    with tarfile.open(f"{WORK}/rtgene_{sid}.tar.tmp", "w") as out:
        for seq in rows[:, 0].astype(int):
            data = faces[seq][0]; ti = tarfile.TarInfo(f"{sid}/face_{seq:06d}.jpg"); ti.size = len(data)
            out.addfile(ti, io.BytesIO(data))
    os.replace(f"{WORK}/rtgene_{sid}.tar.tmp", f"{WORK}/rtgene_{sid}.tar")
    np.savetxt(f"{WORK}/rtgene_{sid}_labels.csv", rows, delimiter=",", fmt="%.8f",
               header="seq,hp0,hp1,gaze0,gaze1,timestamp", comments="")
    sizes = sorted({v[1] for v in faces.values()})
    return sid, f"{len(faces)} faces, {len(rows)} labeled, sizes {sizes}, {time.time()-t0:.0f}s"

with ThreadPoolExecutor(3) as ex:
    for sid, msg in ex.map(lambda f: process(*f), files):
        print(sid, msg, flush=True)

# 全體統計：確認哪一欄是水平（yaw）、哪一欄是垂直（pitch）
summ = {}
allg = []
for p in sorted(glob.glob(f"{WORK}/rtgene_s*_labels.csv")):
    a = np.loadtxt(p, delimiter=",", skiprows=1, ndmin=2); sid = os.path.basename(p)[7:11]
    g = np.degrees(a[:, 3:5]); h = np.degrees(a[:, 1:3]); allg.append(g)
    summ[sid] = {"n": len(a), "gaze_mean": g.mean(0).round(2).tolist(), "gaze_std": g.std(0).round(2).tolist(),
                 "gaze_min": g.min(0).round(1).tolist(), "gaze_max": g.max(0).round(1).tolist(),
                 "head_mean": h.mean(0).round(2).tolist(), "head_std": h.std(0).round(2).tolist(),
                 "frac_within42": float((np.abs(g) <= 42).all(1).mean().round(4))}
g = np.concatenate(allg)
summ["ALL"] = {"n": len(g), "gaze_mean": g.mean(0).round(2).tolist(), "gaze_std": g.std(0).round(2).tolist(),
               "gaze_p1": np.percentile(g, 1, 0).round(1).tolist(), "gaze_p99": np.percentile(g, 99, 0).round(1).tolist(),
               "frac_within42": float((np.abs(g) <= 42).all(1).mean().round(4))}
json.dump(summ, open(f"{WORK}/rtgene_summary.json", "w"), indent=1)
print(json.dumps(summ["ALL"], indent=1))
for k, v in summ.items(): print(k, v["n"], v["gaze_mean"], v["gaze_std"], v.get("frac_within42"))
