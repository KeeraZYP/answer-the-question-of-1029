# train_rtgene.py — L2CS-Net（官方設定）在 RT-GENE 上訓練 B（原始損失）；每次呼叫最多 CHUNK 個 epoch
import os, sys, glob, json, time, gc, importlib.util
import numpy as np, torch, torch.nn as nn, torchvision
from torch.utils.data import Dataset, DataLoader
from PIL import Image

CHUNK  = int(sys.argv[1])
FOLD   = int(os.environ["FOLD"]); EPOCHS = int(os.environ["EPOCHS"])
YAW_COL, PITCH_COL = int(os.environ["YAW_COL"]), int(os.environ["PITCH_COL"])   # labels.csv 中 gaze0/gaze1 的哪一欄
BATCH, LR, ALPHA, SEED = 16, 1e-5, 1.0, 2026
NUM_BINS, BIN_W, ANG_MIN = 28, 3, -42
WORK, DATA = "/kaggle/working", "/tmp/rt"
DEV = "cuda" if torch.cuda.is_available() else "cpu"; NGPU = torch.cuda.device_count()
NAME = f"rtgene_fold{FOLD}_B"

_spec = importlib.util.spec_from_file_location("l2cs_model", "/tmp/L2CS-Net/l2cs/model.py")
_mod = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mod); L2CS = _mod.L2CS

# ---------- 受試者與 fold ----------
# s014、s015 是受試者 002、005 的第二次錄製 → 與原 session 放在同一 fold
PERSON = lambda s: {14: 2, 15: 5}.get(s, s)
sessions = sorted(int(os.path.basename(p)[8:11]) for p in glob.glob(f"{DATA}/rtgene_s*_labels.csv"))
persons = sorted({PERSON(s) for s in sessions})
test_persons = persons[FOLD::3]
print("test persons", test_persons, flush=True)

class RTGENE(Dataset):
    def __init__(self, sess, transform):
        self.t, self.items = transform, []
        for s in sess:
            a = np.loadtxt(f"{DATA}/rtgene_s{s:03d}_labels.csv", delimiter=",", skiprows=1, ndmin=2)
            g = np.degrees(a[:, [3 + YAW_COL, 3 + PITCH_COL]])
            for seq, (yaw, pitch), ts in zip(a[:, 0].astype(int), g, a[:, 5]):
                if abs(yaw) <= 42 and abs(pitch) <= 42:                    # 官方過濾（±42°）
                    self.items.append((f"{DATA}/s{s:03d}/face_{seq:06d}.jpg", float(yaw), float(pitch), s, seq, ts))
        self.bins = np.array(range(-42, 42, 3))
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        p, yaw, pitch = self.items[i][:3]
        with Image.open(p) as im: img = self.t(im.convert("RGB"))
        b = np.digitize([yaw, pitch], self.bins) - 1
        return img, torch.tensor(b, dtype=torch.long), torch.tensor([yaw, pitch], dtype=torch.float32), i

tf = torchvision.transforms.Compose([torchvision.transforms.Resize(224), torchvision.transforms.ToTensor(),
      torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
train_ds = RTGENE([s for s in sessions if PERSON(s) not in test_persons], tf)
test_ds  = RTGENE([s for s in sessions if PERSON(s) in test_persons], tf)
print(f"train {len(train_ds)}  test {len(test_ds)}", flush=True)
if not os.path.exists(f"{WORK}/{NAME}_testindex.csv"):
    np.savetxt(f"{WORK}/{NAME}_testindex.csv", np.array([[i, it[3], it[4], it[5]] for i, it in enumerate(test_ds.items)]),
               delimiter=",", fmt="%.3f", header="idx,session,seq,timestamp", comments="")

def make_loader(ds, shuffle, epoch=0):
    g = torch.Generator(); g.manual_seed(SEED + epoch)
    return DataLoader(ds, batch_size=BATCH if shuffle else 64, shuffle=shuffle, generator=g if shuffle else None,
                      num_workers=4, pin_memory=True)

def build_model():
    torch.manual_seed(SEED)
    m = L2CS(torchvision.models.resnet.Bottleneck, [3, 4, 6, 3], NUM_BINS)
    try: sd = torch.hub.load_state_dict_from_url("https://download.pytorch.org/models/resnet50-19c8e357.pth", progress=False)
    except Exception: sd = torchvision.models.resnet50(weights="IMAGENET1K_V1").state_dict()
    md = m.state_dict(); md.update({k: v for k, v in sd.items() if k in md}); m.load_state_dict(md)
    return m.to(DEV).to(memory_format=torch.channels_last)

def official_bn_mode(m):
    m.train()
    for layer in (m.layer1, m.layer2, m.layer3, m.layer4):
        for name, mod in layer.named_modules():
            if "bn" in name: mod.eval()

def build_optimizer(m):
    ignored  = [p for mod in (m.conv1, m.bn1, m.fc_finetune) for p in mod.parameters()]
    backbone = [p for mod in (m.layer1, m.layer2, m.layer3, m.layer4) for p in mod.parameters()]
    fc       = [p for mod in (m.fc_yaw_gaze, m.fc_pitch_gaze) for p in mod.parameters()]
    return torch.optim.Adam([{"params": ignored, "lr": 0}, {"params": backbone, "lr": LR}, {"params": fc, "lr": LR}], LR)

IDX = torch.arange(NUM_BINS, dtype=torch.float32, device=DEV); ce, mse = nn.CrossEntropyLoss(), nn.MSELoss()
expect_deg = lambda lg: (torch.softmax(lg, 1) * IDX).sum(1) * BIN_W + ANG_MIN
def to3d(y, p):
    y, p = torch.deg2rad(y), torch.deg2rad(p)
    return torch.stack([-torch.cos(p) * torch.sin(y), -torch.sin(p), -torch.cos(p) * torch.cos(y)], 1)
def angular_deg(py, pp, gy, gp):
    return torch.rad2deg(torch.acos((to3d(py, pp) * to3d(gy, gp)).sum(1).clamp(-1 + 1e-6, 1 - 1e-6)))

@torch.no_grad()
def evaluate(m, keep):
    m.eval(); errs, rows = [], []
    for img, bins, cont, idx in make_loader(test_ds, False):
        img, cont = img.to(DEV).to(memory_format=torch.channels_last), cont.to(DEV)
        with torch.autocast("cuda", enabled=DEV == "cuda"): oy, op = m(img)
        py, pp = expect_deg(oy.float()), expect_deg(op.float()); e = angular_deg(py, pp, cont[:, 0], cont[:, 1])
        errs.append(e.cpu())
        if keep: rows += np.column_stack([idx.numpy(), cont.cpu().numpy(), py.cpu().numpy(), pp.cpu().numpy(), e.cpu().numpy()]).tolist()
    official_bn_mode(m); return float(torch.cat(errs).mean()), rows

m = build_model(); opt = build_optimizer(m); official_bn_mode(m)
net = nn.DataParallel(m) if NGPU > 1 else m
scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
hist, start = [], 0
if os.path.exists(f"{WORK}/{NAME}.pt"):
    s = torch.load(f"{WORK}/{NAME}.pt", map_location=DEV, weights_only=False)
    m.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); scaler.load_state_dict(s["scaler"])
    hist, start = s["hist"], s["epoch"] + 1; del s
    print(f"resume from epoch {start + 1}", flush=True)

for ep in range(start, min(EPOCHS, start + CHUNK)):
    t0, agg, n = time.time(), np.zeros(3), 0
    for k, (img, bins, cont, _) in enumerate(make_loader(train_ds, True, ep)):
        img = img.to(DEV, non_blocking=True).to(memory_format=torch.channels_last); bins, cont = bins.to(DEV), cont.to(DEV)
        with torch.autocast("cuda", enabled=DEV == "cuda"): oy, op = net(img)
        oy, op = oy.float(), op.float(); py, pp = expect_deg(oy), expect_deg(op)
        loss = ce(oy, bins[:, 0]) + ALPHA * mse(py, cont[:, 0]) + ce(op, bins[:, 1]) + ALPHA * mse(pp, cont[:, 1])
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        with torch.no_grad(): ang = angular_deg(py, pp, cont[:, 0], cont[:, 1]).mean().item()
        agg += [loss.item(), ang, (mse(py, cont[:, 0]) + mse(pp, cont[:, 1])).item()]; n += 1
        if k == 199 and ep == start:
            per = (time.time() - t0) / 200; print(f"  speed {per*1000:.0f} ms/iter → ~{per*len(train_ds)/BATCH/60:.1f} min/epoch", flush=True)
    keep = ep >= EPOCHS - 3
    mae, rows = evaluate(m, keep); agg /= n
    hist.append({"epoch": ep + 1, "loss": agg[0], "train_ang": agg[1], "train_mse": agg[2], "test_mae": mae, "sec": time.time() - t0})
    print(f"[B] ep {ep+1:2d}/{EPOCHS}  loss {agg[0]:.3f}  train_ang {agg[1]:.2f}°  test {mae:.3f}°  ({time.time()-t0:.0f}s)", flush=True)
    torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "hist": hist, "epoch": ep},
               f"{WORK}/{NAME}.pt.tmp"); os.replace(f"{WORK}/{NAME}.pt.tmp", f"{WORK}/{NAME}.pt")
    if keep:
        np.savetxt(f"{WORK}/{NAME}_pred_ep{ep+1:02d}.csv", np.array(rows), delimiter=",", fmt="%.5f",
                   header="idx,gt_yaw,gt_pitch,pred_yaw,pred_pitch,ang_err", comments="")
    json.dump({"fold": FOLD, "test_persons": test_persons, "yaw_col": YAW_COL, "pitch_col": PITCH_COL,
               "n_train": len(train_ds), "n_test": len(test_ds), "history": hist}, open(f"{WORK}/{NAME}_hist.json", "w"), indent=1)
    gc.collect()
