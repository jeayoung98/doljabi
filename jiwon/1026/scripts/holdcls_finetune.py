"""홀드 유형 7클래스(jug/crimp/sloper/pinch/pocket/volume/chip, guide v3) 미세조정 + 평가 벽 채점.
  python scripts/holdcls_finetune.py --ours data/labels/G04_053_v2.json --eval data/labels/G05_104_types.json --eval-wall G05_104_SD1.jpg
--mix 로 학습 데이터 조합을 고른다(pan / ours / both). 여러 개 주면 각각 --seeds 번 돌려 평균을 낸다.
시작점은 PanClimb 12클래스 모델(weights/holdcls_resnet50.pt)의 백본, 마지막 층만 6클래스로 새로.
평가 벽은 학습·모델 선택에 쓰지 않는다(고정 epoch). 사람 라벨 unknown / not_hold 와 확인 안 한 규칙 답은 학습·채점에서 뺀다.
기준선: 053 최빈값 한 가지로 답하기, Mask R-CNN volume + 규칙 chip + 나머지는 최빈값.
--spz: Kaggle Spaziani(Indoor Climbing Gym Hold Classification, CC BY-SA 4.0) Final_Dataset 을 더하는 조합.
  both+spz = both + 실사진(160장), both+spzsyn = both+spz + 합성(--syn-cap 개 무작위). 우리 053+G01 비율은 --ours-share 로 그대로 둔다.
"""
import argparse, json, os, sys, collections, numpy as np, cv2, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from holdcls_train import crop, load_split, to_tensor, prep, build, evaluate

TYPES = ["jug", "crimp", "sloper", "pinch", "pocket", "volume", "chip"]   # guide v3 (chip = 코딱지)
PAN_MAP = {t: t for t in TYPES if t != "chip"} | {"jib": "chip"}          # PanClimb jib(작은 발 홀드) -> chip
SPZ_NAMES = ["crimp", "jug", "pinch", "pocket", "sloper", "volume"]       # Spaziani class id 0~5 (Crimp, Jug, Pinch, Pocket, Slope, Volume). 10/26 crop 그림으로 확인

def load_spz(root, synthetic, cap=None, seed=0):
    """Spaziani Final_Dataset(train+valid+test) YOLO 박스 -> crop. 합성 이미지는 파일명이 image_ 로 시작한다."""
    X, Y = [], []
    for s in ("train", "valid", "test"):
        d = os.path.join(root, "Final_Dataset", s)
        for fn in sorted(os.listdir(os.path.join(d, "images"))):
            if fn.startswith("image_") != synthetic: continue
            img = cv2.imdecode(np.fromfile(os.path.join(d, "images", fn), np.uint8), cv2.IMREAD_COLOR); H, W = img.shape[:2]
            for line in open(os.path.join(d, "labels", os.path.splitext(fn)[0] + ".txt")):
                k, cx, cy, w, h = line.split(); w, h = float(w) * W, float(h) * H
                if w >= 4 and h >= 4: X.append(crop(img, [float(cx) * W - w / 2, float(cy) * H - h / 2, w, h])); Y.append(TYPES.index(SPZ_NAMES[int(k)]))
    X, Y = np.stack(X), np.array(Y)
    if cap and len(Y) > cap: idx = np.random.RandomState(seed).choice(len(Y), cap, replace=False); X, Y = X[idx], Y[idx]
    return X, Y

def load_ours(coco, images, wall=None):
    c = json.load(open(coco, encoding="utf-8")); names = {i["id"]: i["file_name"] for i in c["images"]}; X, Y, cache = [], [], {}
    for x in c["annotations"]:
        fn = names[x["image_id"]]; at = x.get("attributes", {}); t = at.get("hold_type")
        if x["category_id"] != 1 or t not in TYPES or at.get("type_confirmed") is False or (wall and fn != wall): continue   # 확인 안 한 규칙 답(*) 제외
        if fn not in cache: cache[fn] = cv2.imdecode(np.fromfile(os.path.join(images, fn), np.uint8), cv2.IMREAD_COLOR)   # cv2.imread 는 Windows 한글 경로를 못 읽음
        X.append(crop(cache[fn], x["bbox"])); Y.append(TYPES.index(t))
    return np.stack(X), np.array(Y)

def load_rule(coco, wall):
    """load_ours 와 같은 순서·필터로 미리 채움 목록: Mask R-CNN auto_volume -> volume, 규칙 chip -> chip, 아니면 None."""
    c = json.load(open(coco, encoding="utf-8")); names = {i["id"]: i["file_name"] for i in c["images"]}; out = []
    for x in c["annotations"]:
        at = x.get("attributes", {}); t = at.get("hold_type")
        if x["category_id"] != 1 or t not in TYPES or at.get("type_confirmed") is False or names[x["image_id"]] != wall: continue
        out.append("volume" if at.get("auto_volume") else "chip" if at.get("rule_type") == "chip" else None)
    return out

def train(X, Y, init, dev, epochs, lr, bs, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    m = build(12); m.load_state_dict(torch.load(init, map_location="cpu")["state_dict"]); m.fc = nn.Linear(m.fc.in_features, len(TYPES)); m.to(dev)
    cnt = np.bincount(Y, minlength=len(TYPES)).clip(1); w = torch.tensor((cnt.max() / cnt) ** 0.5, dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4); steps = epochs * ((len(Y) + bs - 1) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1); lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    for _ in range(epochs):
        m.train(); perm = np.random.permutation(len(Y))
        for k in range(0, len(perm), bs):
            idx = perm[k:k + bs]; x = prep(to_tensor(X[idx], dev), True); y = torch.from_numpy(Y[idx]).to(dev)
            with torch.autocast("cuda", enabled=dev == "cuda"): loss = lossf(m(x), y)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
    return m

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ours", required=True); ap.add_argument("--eval", required=True); ap.add_argument("--eval-wall", required=True)
    ap.add_argument("--images", default="data/raw/empty_walls"); ap.add_argument("--pan", default="data/public/panclimb"); ap.add_argument("--init", default="weights/holdcls_resnet50.pt")
    ap.add_argument("--mix", nargs="+", default=["pan", "ours", "both"]); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--bs", type=int, default=64); ap.add_argument("--ours-share", type=float, default=0.3)
    ap.add_argument("--spz", default="data/public/kaggle_spaziani"); ap.add_argument("--syn-cap", type=int, default=15000)
    ap.add_argument("--save", default="weights/holdcls_types_both.pt"); ap.add_argument("--save-mix", default="both"); a = ap.parse_args()
    from sklearn.metrics import f1_score, cohen_kappa_score, confusion_matrix
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xo, Yo = load_ours(a.ours, a.images); Xe, Ye = load_ours(a.eval, a.images, a.eval_wall)
    pan_names = list(PAN_MAP); P = [load_split(a.pan, s, pan_names) for s in ("train", "valid", "test")]
    Xp = np.concatenate([p[0] for p in P]); Yp = np.array([TYPES.index(PAN_MAP[pan_names[k]]) for k in np.concatenate([p[1] for p in P])])
    cn = lambda y: {TYPES[k]: int(v) for k, v in enumerate(np.bincount(y, minlength=len(TYPES)))}
    print(f"ours {len(Yo)} {cn(Yo)}\npanclimb {len(Yp)} {cn(Yp)}\neval {a.eval_wall} {len(Ye)} {cn(Ye)}")
    maj = np.bincount(Yo, minlength=len(TYPES)).argmax(); F = lambda pr: f1_score(Ye, pr, average="macro", labels=range(len(TYPES)), zero_division=0)
    print(f"\nbaseline 'always {TYPES[maj]}' (053 최빈값): acc {np.mean(Ye == maj):.3f}  macro-F1 {F(np.full_like(Ye, maj)):.3f}")
    rule = np.array(load_rule(a.eval, a.eval_wall), dtype=object)
    pr = np.array([TYPES.index(r) if r else maj for r in rule])
    print(f"baseline 'Mask R-CNN volume + rule chip, else {TYPES[maj]}': acc {np.mean(pr == Ye):.3f}  macro-F1 {F(pr):.3f}")
    from holdcls_semi import load_consensus
    Xc, Yc = load_consensus(a.eval, a.images, a.eval_wall); print(f"consensus (나 = 전문가 A) {len(Yc)} {cn(Yc)}")
    if any(m.startswith("both+spz") for m in a.mix):
        Xs, Ys = load_spz(a.spz, False); print(f"spaziani real {len(Ys)} {cn(Ys)}")
    if "both+spzsyn" in a.mix:
        Xy, Yy = load_spz(a.spz, True, a.syn_cap); print(f"spaziani synthetic (cap {a.syn_cap}) {len(Yy)} {cn(Yy)}")
    for mix in a.mix:
        if mix == "pan": X, Y = Xp, Yp
        elif mix == "ours": X, Y = Xo, Yo
        else:
            Xb, Yb = ([Xp, Xs, Xy], [Yp, Ys, Yy]) if mix == "both+spzsyn" else ([Xp, Xs], [Yp, Ys]) if mix == "both+spz" else ([Xp], [Yp])
            n = sum(len(y) for y in Yb); rep = max(1, round(a.ours_share * n / ((1 - a.ours_share) * len(Yo))))
            X, Y = np.concatenate(Xb + [Xo] * rep), np.concatenate(Yb + [Yo] * rep)
        accs, f1s, ks, cms, cas = [], [], [], [], []
        for s in range(a.seeds):
            ep = a.epochs if mix != "ours" else a.epochs * 10   # 053 만이면 136개라 epoch 당 step 이 적어 늘려 줌
            m = train(X, Y, a.init, dev, ep, a.lr, a.bs, s); pr = evaluate(m, Xe, Ye, dev).argmax(1); pc = evaluate(m, Xc, Yc, dev).argmax(1)
            accs.append(np.mean(pr == Ye)); f1s.append(f1_score(Ye, pr, average="macro", labels=range(len(TYPES)), zero_division=0)); ks.append(cohen_kappa_score(Ye, pr))
            cms.append(confusion_matrix(Ye, pr, labels=range(len(TYPES)))); cas.append(np.mean(pc == Yc))
            print(f"  [{mix}] seed {s}: G05 acc {accs[-1]:.3f} F1 {f1s[-1]:.3f} | consensus acc {cas[-1]:.3f}", flush=True)
            if mix == a.save_mix and s == 0 and a.save: torch.save({"state_dict": {k: v.cpu() for k, v in m.state_dict().items()}, "classes": TYPES, "arch": "resnet50"}, a.save)
        print(f"\n[{mix}] train {len(Y)}{' (ours x' + str(rep) + ')' if mix.startswith('both') else ''}  acc {np.mean(accs):.3f}±{np.std(accs):.3f}  macro-F1 {np.mean(f1s):.3f}±{np.std(f1s):.3f}  kappa {np.mean(ks):.3f}  consensus acc {np.mean(cas):.3f}±{np.std(cas):.3f}")
        cm = sum(cms); print("  recall per class", {TYPES[k]: round(cm[k, k] / cm[k].sum(), 2) for k in range(len(TYPES)) if cm[k].sum()})
        print("  confusion (sum over seeds) rows=human cols=model", TYPES); print(cm, flush=True)

if __name__ == "__main__": main()
