"""깊이 지도 실험: 홀드 crop 마다 Depth Anything V2 Small 로 상대 깊이를 만들어, 분류기에 RGB + 깊이(4채널)로 넣고 RGB 만과 비교.
  python scripts/holdcls_depth.py            (깊이는 data/cache/depth_*.npz 에 저장해 두고 다시 쓴다)
  python scripts/holdcls_depth.py --viz-only (홀드 몇 개의 깊이 등고선 그림만 out/depth_contours.jpg 로)
깊이 모델: depth-anything/Depth-Anything-V2-Small-hf (Apache-2.0, 24.8M). crop 마다 상대 깊이를 평균 0·표준편차 1 로 맞춘다.
학습 데이터 = PanClimb + 우리(053+G01, holdcls_semi 의 base 와 같음). 채점 = G05 정리본 + 합의 96.
"""
import argparse, json, os, sys, numpy as np, cv2, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from holdcls_train import SIZE, INP, MEAN, STD, build, load_split
from holdcls_finetune import TYPES, PAN_MAP, load_ours
from holdcls_semi import load_consensus

def depth_maps(X, dev, bs=32):
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    proc = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf"); m = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").to(dev).eval()
    out = []
    for k in range(0, len(X), bs):
        inp = proc(images=[x[:, :, ::-1] for x in X[k:k + bs]], return_tensors="pt").to(dev)
        with torch.no_grad(), torch.autocast("cuda"): d = m(**inp).predicted_depth.float()
        d = torch.nn.functional.interpolate(d[:, None], size=(SIZE, SIZE), mode="bilinear", align_corners=False)[:, 0]
        d = (d - d.mean((1, 2), keepdim=True)) / (d.std((1, 2), keepdim=True) + 1e-6); out.append(d.half().cpu().numpy())
    return np.concatenate(out)

def cached(name, X, dev):
    p = f"data/cache/depth_{name}.npz"
    if os.path.exists(p):
        D = np.load(p)["d"]
        if len(D) == len(X): return D
    os.makedirs("data/cache", exist_ok=True); D = depth_maps(X, dev); np.savez_compressed(p, d=D); print(f"  depth {name}: {len(D)} -> {p}", flush=True); return D

def prep4(x, d, train):                                       # x: (n,3,S,S) 0-1 RGB, d: (n,1,S,S) 정규화 깊이
    n = x.shape[0]
    if train:
        f = torch.rand(n, 1, 1, 1, device=x.device) < 0.5; x = torch.where(f, x.flip(3), x); d = torch.where(f, d.flip(3), d)
        x = (x * (0.8 + 0.4 * torch.rand(n, 1, 1, 1, device=x.device))).clamp(0, 1); i, j = np.random.randint(0, SIZE - INP + 1, 2)
    else: i = j = (SIZE - INP) // 2
    x = (x[:, :, i:i + INP, j:j + INP] - MEAN.to(x.device)) / STD.to(x.device)
    return torch.cat([x, d[:, :, i:i + INP, j:j + INP]], 1)

def model(init, channels, dev):
    m = build(12); m.load_state_dict(torch.load(init, map_location="cpu")["state_dict"]); m.fc = nn.Linear(m.fc.in_features, len(TYPES))
    if channels == 4:
        w = m.conv1.weight.data; c = nn.Conv2d(4, 64, 7, 2, 3, bias=False); c.weight.data[:, :3] = w; c.weight.data[:, 3:] = w.mean(1, keepdim=True); m.conv1 = c
    return m.to(dev)

def batch(X, D, idx, dev, ch, train):
    x = torch.from_numpy(X[idx][..., ::-1].copy()).to(dev).permute(0, 3, 1, 2).float() / 255
    if ch == 3: x = (x if not train else x)                    # RGB 만: 같은 함수로 깊이 0 채널을 만들고 버린다
    d = torch.from_numpy(D[idx].astype(np.float32)).to(dev)[:, None] if D is not None else torch.zeros_like(x[:, :1])
    z = prep4(x, d, train); return z if ch == 4 else z[:, :3]

def run(X, D, Y, Xe, De, Ye, Xc, Dc, Yc, ch, a, seed, dev):
    torch.manual_seed(seed); np.random.seed(seed); m = model(a.init, ch, dev)
    cnt = np.bincount(Y, minlength=len(TYPES)).clip(1); w = torch.tensor((cnt.max() / cnt) ** 0.5, dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4); steps = a.epochs * ((len(Y) + a.bs - 1) // a.bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1); lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05); sc = torch.amp.GradScaler()
    for _ in range(a.epochs):
        m.train(); perm = np.random.permutation(len(Y))
        for k in range(0, len(perm), a.bs):
            idx = perm[k:k + a.bs]; y = torch.from_numpy(Y[idx]).to(dev)
            with torch.autocast("cuda"): loss = lossf(m(batch(X, D, idx, dev, ch, True)), y)
            opt.zero_grad(); sc.scale(loss).backward(); sc.step(opt); sc.update(); sch.step()
    m.eval(); P = lambda X_, D_: np.concatenate([m(batch(X_, D_, np.arange(k, min(k + 128, len(X_))), dev, ch, False)).argmax(1).cpu().numpy() for k in range(0, len(X_), 128)])
    with torch.no_grad(), torch.autocast("cuda"): pe, pc = P(Xe, De), P(Xc, Dc)
    return pe, pc

def viz(X, D, Y, out):
    tiles = []
    for t in range(len(TYPES)):
        idx = np.where(Y == t)[0][:4]
        for i in idx:
            im = cv2.resize(X[i], (192, 192)); d = cv2.resize(D[i].astype(np.float32), (192, 192)); v = cv2.normalize(d, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            col = cv2.applyColorMap(v, cv2.COLORMAP_INFERNO); levels = np.linspace(d.min(), d.max(), 9)[1:-1]
            for L in levels:
                cs, _ = cv2.findContours((d >= L).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, cs, -1, (255, 255, 255), 1); cv2.drawContours(col, cs, -1, (255, 255, 255), 1)
            pair = np.hstack([im, col]); cv2.putText(pair, TYPES[t], (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1); tiles.append(pair)
    rows = [np.hstack(tiles[k:k + 4]) for k in range(0, len(tiles) - len(tiles) % 4, 4)]
    cv2.imencode(".jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(out); print("viz ->", out)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ours", default="data/labels/train_types_v3.json"); ap.add_argument("--eval", default="data/labels/G05_104_types.json")
    ap.add_argument("--eval-wall", default="G05_104_SD1.jpg"); ap.add_argument("--images", default="data/raw/empty_walls"); ap.add_argument("--pan", default="data/public/panclimb")
    ap.add_argument("--init", default="weights/holdcls_resnet50.pt"); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--bs", type=int, default=64); ap.add_argument("--viz-only", action="store_true"); a = ap.parse_args()
    from sklearn.metrics import f1_score
    dev = "cuda"; Xo, Yo = load_ours(a.ours, a.images); Do = cached("ours", Xo, dev)
    viz(Xo, Do, Yo, "out/depth_contours.jpg")
    if a.viz_only: return
    Xe, Ye = load_ours(a.eval, a.images, a.eval_wall); De = cached("g05", Xe, dev); Xc, Yc = load_consensus(a.eval, a.images, a.eval_wall); Dc = cached("consensus", Xc, dev)
    pan_names = list(PAN_MAP); P = [load_split(a.pan, s, pan_names) for s in ("train", "valid", "test")]
    Xp = np.concatenate([p[0] for p in P]); Yp = np.array([TYPES.index(PAN_MAP[pan_names[k]]) for k in np.concatenate([p[1] for p in P])]); Dp = cached("panclimb", Xp, dev)
    rep = max(1, round(0.3 * len(Yp) / (0.7 * len(Yo)))); X = np.concatenate([Xp] + [Xo] * rep); D = np.concatenate([Dp] + [Do] * rep); Y = np.concatenate([Yp] + [Yo] * rep)
    F = lambda y, p: f1_score(y, p, average="macro", labels=range(len(TYPES)), zero_division=0)
    for ch in (3, 4):
        R = []
        for s in range(a.seeds):
            pe, pc = run(X, D, Y, Xe, De, Ye, Xc, Dc, Yc, ch, a, s, dev); R.append((np.mean(pe == Ye), F(Ye, pe), np.mean(pc == Yc)))
            print(f"  [{'RGB' if ch == 3 else 'RGB+depth'}] seed {s}: G05 acc {R[-1][0]:.3f} F1 {R[-1][1]:.3f} | consensus acc {R[-1][2]:.3f}", flush=True)
        R = np.array(R); print(f"[{'RGB' if ch == 3 else 'RGB+depth'}] G05 acc {R[:, 0].mean():.3f}±{R[:, 0].std():.3f}  F1 {R[:, 1].mean():.3f}±{R[:, 1].std():.3f}  consensus acc {R[:, 2].mean():.3f}±{R[:, 2].std():.3f}", flush=True)

if __name__ == "__main__": main()
