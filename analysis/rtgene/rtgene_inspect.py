import os, tarfile, json, urllib.request, collections, io
import numpy as np
from PIL import Image
URL = "https://zenodo.org/records/2529036/files/s012_glasses.tar?download=1"
dst = "/tmp/s012_glasses.tar"
if not os.path.exists(dst):
    urllib.request.urlretrieve(URL, dst)
print("size MB", os.path.getsize(dst) / 1e6)
out = {"dirs": {}, "files_sample": [], "labels": {}}
with tarfile.open(dst) as tf:
    members = tf.getmembers()
    cnt = collections.Counter(os.path.dirname(m.name) for m in members if m.isfile())
    out["dirs"] = dict(sorted(cnt.items()))
    files = [m.name for m in members if m.isfile()]
    out["files_sample"] = files[:15] + [f for f in files if f.endswith(".txt") or f.endswith(".yaml")][:20]
    for m in members:
        if m.isfile() and m.name.endswith(".txt"):
            txt = tf.extractfile(m).read().decode(errors="replace").splitlines()
            out["labels"][m.name] = {"n_lines": len(txt), "head": txt[:6]}
    sizes = {}
    for d in out["dirs"]:
        ims = [m for m in members if m.isfile() and os.path.dirname(m.name) == d and m.name.lower().endswith((".png", ".jpg"))]
        if ims:
            im = Image.open(io.BytesIO(tf.extractfile(ims[0]).read()))
            sizes[d] = [im.size, im.mode, os.path.basename(ims[0].name)]
    out["image_sizes"] = sizes
    lab = [n for n in out["labels"] if n.endswith("label_combined.txt")]
    if lab:
        rows = []
        for line in tf.extractfile(lab[0]).read().decode().splitlines():
            parts = [p.strip(" []()") for p in line.replace(",", " ").split()]
            try: rows.append([float(p) for p in parts])
            except ValueError: pass
        a = np.array([r for r in rows if len(r) == len(rows[0])])
        out["label_stats"] = {"ncol": int(a.shape[1]), "min": a.min(0).round(4).tolist(), "max": a.max(0).round(4).tolist(),
                              "mean": a.mean(0).round(4).tolist(), "std": a.std(0).round(4).tolist()}
json.dump(out, open("/kaggle/working/rtgene_inspect.json", "w"), indent=1)
print(json.dumps(out, indent=1)[:3000])
