"""홀드 crop 분류기 학습 (PanClimb 12클래스: 유형 + downhold/sidepull/undercling + volume/tape).
  python scripts/holdcls_train.py --root data/public/panclimb --out weights/holdcls_resnet50.pt
train 으로 학습, valid+test 로 평가(원본 사진이 겹치지 않음). ImageNet ResNet50(torch hub 캐시)에서 미세조정.
증강은 좌우 뒤집기·밝기·작은 이동만. 상하 뒤집기는 undercling <-> downhold 를 바꾸므로 쓰지 않는다.
"""
import argparse, json, os, collections, numpy as np, cv2, torch, torch.nn as nn, torchvision

SIZE, INP = 128, 112
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

def crop(img, bbox, size=SIZE):
    """bbox 주변 정사각형(여백 15%)을 잘라 size x size BGR 로."""
    x, y, w, h = bbox; s = max(w, h) * 1.3 + 8; cx, cy = x + w / 2, y + h / 2
    x0, y0, x1, y1 = int(round(cx - s / 2)), int(round(cy - s / 2)), int(round(cx + s / 2)), int(round(cy + s / 2))
    H, W = img.shape[:2]; pad = max(0, -x0, -y0, x1 - W, y1 - H)
    if pad: img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT); x0 += pad; y0 += pad; x1 += pad; y1 += pad
    return cv2.resize(img[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)

def load_split(root, split, classes=None):
    c = json.load(open(os.path.join(root, split, "_annotations.coco.json"), encoding="utf-8")); cats = {x["id"]: x["name"] for x in c["categories"]}
    names = classes or sorted({cats[x["category_id"]] for x in c["annotations"]})
    by = collections.defaultdict(list)
    for x in c["annotations"]: by[x["image_id"]].append(x)
    X, Y = [], []
    for im in c["images"]:
        img = cv2.imdecode(np.fromfile(os.path.join(root, split, im["file_name"]), np.uint8), cv2.IMREAD_COLOR)   # cv2.imread 는 Windows 한글 경로를 못 읽음
        for x in by[im["id"]]:
            n = cats[x["category_id"]]
            if n in names and x["bbox"][2] >= 4 and x["bbox"][3] >= 4: X.append(crop(img, x["bbox"])); Y.append(names.index(n))
    return np.stack(X), np.array(Y), names

def to_tensor(X, dev):   # uint8 BGR NHWC -> float RGB NCHW
    return torch.from_numpy(X[..., ::-1].copy()).to(dev).permute(0, 3, 1, 2).float() / 255

def prep(x, train):
    n = x.shape[0]
    if train:
        x = torch.where(torch.rand(n, 1, 1, 1, device=x.device) < 0.5, x.flip(3), x)                      # 좌우만
        x = (x * (0.8 + 0.4 * torch.rand(n, 1, 1, 1, device=x.device))).clamp(0, 1)
        i, j = np.random.randint(0, SIZE - INP + 1, 2); x = x[:, :, i:i + INP, j:j + INP]
    else:
        o = (SIZE - INP) // 2; x = x[:, :, o:o + INP, o:o + INP]
    return (x - MEAN.to(x.device)) / STD.to(x.device)

def build(nc):
    m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(m.fc.in_features, nc); return m

def evaluate(m, X, Y, dev, bs=256):
    m.eval(); P = []
    with torch.no_grad(), torch.autocast("cuda", enabled=dev == "cuda"):
        for k in range(0, len(X), bs): P.append(m(prep(to_tensor(X[k:k + bs], dev), False)).float().softmax(1).cpu())
    return torch.cat(P).numpy()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="data/public/panclimb"); ap.add_argument("--out", default="weights/holdcls_resnet50.pt")
    ap.add_argument("--epochs", type=int, default=15); ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=3e-4); a = ap.parse_args()
    from sklearn.metrics import f1_score, classification_report, confusion_matrix
    torch.manual_seed(0); np.random.seed(0); dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xtr, Ytr, names = load_split(a.root, "train")
    Xv1, Yv1, _ = load_split(a.root, "valid", names); Xv2, Yv2, _ = load_split(a.root, "test", names)
    Xva, Yva = np.concatenate([Xv1, Xv2]), np.concatenate([Yv1, Yv2])
    print(f"classes {names}\ntrain crops {len(Ytr)}  eval crops {len(Yva)}  device {dev}")
    cnt = np.bincount(Ytr, minlength=len(names)); w = torch.tensor((cnt.max() / cnt) ** 0.5, dtype=torch.float32, device=dev)   # 빈도 역수의 제곱근
    m = build(len(names)).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * ((len(Ytr) + a.bs - 1) // a.bs); sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05); scaler = torch.amp.GradScaler(enabled=dev == "cuda"); best = (-1, None)
    for ep in range(a.epochs):
        m.train(); perm = np.random.permutation(len(Ytr)); tot = 0
        for k in range(0, len(perm), a.bs):
            idx = perm[k:k + a.bs]; x = prep(to_tensor(Xtr[idx], dev), True); y = torch.from_numpy(Ytr[idx]).to(dev)
            with torch.autocast("cuda", enabled=dev == "cuda"): loss = lossf(m(x), y)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step(); tot += loss.item() * len(idx)
        pred = evaluate(m, Xva, Yva, dev).argmax(1); f1 = f1_score(Yva, pred, average="macro"); acc = (pred == Yva).mean()
        print(f"epoch {ep + 1:2d}  loss {tot / len(Ytr):.3f}  eval acc {acc:.3f}  macro-F1 {f1:.3f}")
        if f1 > best[0]: best = (f1, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}, ep + 1)
    m.load_state_dict(best[1]); os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save({"state_dict": best[1], "classes": names, "size": SIZE, "inp": INP, "arch": "resnet50"}, a.out)
    pred = evaluate(m, Xva, Yva, dev).argmax(1)
    print(f"\nbest epoch {best[2]}  macro-F1 {best[0]:.3f}  saved {a.out}\n")
    print(classification_report(Yva, pred, labels=list(range(len(names))), target_names=names, digits=2, zero_division=0))
    print("confusion (rows=true, cols=pred):", names); print(confusion_matrix(Yva, pred, labels=list(range(len(names)))))

if __name__ == "__main__": main()
