"""준지도 학습(의사 라벨): 라벨 없는 Kaggle 홀드에 선생 모델 예측을 붙여 학생 모델을 학습하고 G05 로 채점.
  python scripts/holdcls_semi.py
1) 선생 = weights/holdcls_types_v3_053G01.pt (053+G01 사람 정답으로 학습)
2) data/public/kaggle_hold_seg/unlabeled_detections.json 의 hold(검출 점수 >= --det-score) 를 잘라 선생이 예측,
   확신 >= --conf 인 것만 유형별 최대 --cap 개(무작위) 의사 라벨로 쓴다
3) 학생 비교: base = PanClimb + 우리(053+G01) / pseudo = base + 의사 라벨. 각 --seeds 번
4) 채점: G05 정리본(사람 확인, unknown·not_hold 제외) + 합의 96(나와 전문가 A 의 답이 같은 G05 홀드)
"""
import argparse, json, os, sys, random, collections, numpy as np, cv2, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from holdcls_train import crop, evaluate, build, load_split
from holdcls_finetune import TYPES, PAN_MAP, load_ours, train

def load_consensus(coco, images, wall):
    c = json.load(open(coco, encoding="utf-8")); img = cv2.imdecode(np.fromfile(os.path.join(images, wall), np.uint8), cv2.IMREAD_COLOR); X, Y = [], []
    for a in c["annotations"]:
        at = a.get("attributes", {}); t = at.get("hold_type")
        if a["category_id"] == 1 and at.get("type_confirmed") and t in TYPES and at.get("expert", {}).get("A") == t: X.append(crop(img, a["bbox"])); Y.append(TYPES.index(t))
    return np.stack(X), np.array(Y)

def teacher(path, dev):
    m = build(12); m.fc = nn.Linear(m.fc.in_features, len(TYPES)); m.load_state_dict(torch.load(path, map_location="cpu")["state_dict"]); return m.to(dev).eval()

def pseudo_labels(a, dev):
    m = teacher(a.teacher, dev); c = json.load(open(a.unlabeled, encoding="utf-8")); by = collections.defaultdict(list)
    for x in c["annotations"]:
        if x["category_id"] == 1 and x["attributes"].get("score", 0) >= a.det_score and min(x["bbox"][2:]) >= 12: by[x["image_id"]].append(x)
    pool = collections.defaultdict(list); seen = 0; rng = random.Random(0)
    for k, im in enumerate(c["images"], 1):
        H = by.get(im["id"])
        if not H: continue
        img = cv2.imdecode(np.fromfile(os.path.join(a.kaggle, im["file_name"]), np.uint8), cv2.IMREAD_COLOR)   # EXIF 회전 반영
        X = np.stack([crop(img, x["bbox"]) for x in H]); P = evaluate(m, X, np.zeros(len(X), int), dev); seen += len(X)
        for xi, p in zip(X, P):
            t = int(p.argmax())
            if p[t] >= a.conf: pool[t].append((float(p[t]), xi))
        for t in pool:                                                                  # 메모리: 유형별 cap*3 넘으면 무작위로 줄임
            if len(pool[t]) > a.cap * 3: rng.shuffle(pool[t]); pool[t] = pool[t][:a.cap * 2]
        if k % 300 == 0: print(f"  teacher {k}/{len(c['images'])} images, holds {seen}, confident {sum(len(v) for v in pool.values())}", flush=True)
    Xs, Ys = [], []
    for t, v in pool.items():
        rng.shuffle(v); v = v[:a.cap]; Xs += [x for _, x in v]; Ys += [t] * len(v)
    print(f"pseudo labels: holds scored {seen}, kept {len(Ys)} -> " + str({TYPES[t]: Ys.count(t) for t in range(len(TYPES))}), flush=True)
    return np.stack(Xs), np.array(Ys)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="weights/holdcls_types_v3_053G01.pt"); ap.add_argument("--unlabeled", default="data/public/kaggle_hold_seg/unlabeled_detections.json")
    ap.add_argument("--kaggle", default="data/public/kaggle_hold_seg"); ap.add_argument("--ours", default="data/labels/train_types_v3.json")
    ap.add_argument("--eval", default="data/labels/G05_104_types.json"); ap.add_argument("--eval-wall", default="G05_104_SD1.jpg"); ap.add_argument("--images", default="data/raw/empty_walls")
    ap.add_argument("--pan", default="data/public/panclimb"); ap.add_argument("--init", default="weights/holdcls_resnet50.pt")
    ap.add_argument("--det-score", type=float, default=0.7); ap.add_argument("--conf", type=float, default=0.9); ap.add_argument("--cap", type=int, default=1500)
    ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--save", default="weights/holdcls_semi_seed0.pt"); a = ap.parse_args()
    from sklearn.metrics import f1_score
    dev = "cuda"
    Xq, Yq = pseudo_labels(a, dev)
    Xo, Yo = load_ours(a.ours, a.images)
    Xe, Ye = load_ours(a.eval, a.images, a.eval_wall); Xc, Yc = load_consensus(a.eval, a.images, a.eval_wall)
    pan_names = list(PAN_MAP); P = [load_split(a.pan, s, pan_names) for s in ("train", "valid", "test")]
    Xp = np.concatenate([p[0] for p in P]); Yp = np.array([TYPES.index(PAN_MAP[pan_names[k]]) for k in np.concatenate([p[1] for p in P])])
    rep = max(1, round(0.3 * len(Yp) / (0.7 * len(Yo))))
    print(f"ours {len(Yo)} (x{rep}), panclimb {len(Yp)}, pseudo {len(Yq)} | eval G05 {len(Ye)}, consensus {len(Yc)}", flush=True)
    F = lambda y, p: f1_score(y, p, average="macro", labels=range(len(TYPES)), zero_division=0)
    for mix in ("base", "pseudo"):
        X = np.concatenate([Xp] + [Xo] * rep + ([Xq] if mix == "pseudo" else [])); Y = np.concatenate([Yp] + [Yo] * rep + ([Yq] if mix == "pseudo" else []))
        R = []
        for s in range(a.seeds):
            m = train(X, Y, a.init, dev, a.epochs, a.lr, a.bs, s)
            pe, pc = evaluate(m, Xe, Ye, dev).argmax(1), evaluate(m, Xc, Yc, dev).argmax(1)
            R.append((np.mean(pe == Ye), F(Ye, pe), np.mean(pc == Yc))); print(f"  [{mix}] seed {s}: G05 acc {R[-1][0]:.3f} F1 {R[-1][1]:.3f} | consensus acc {R[-1][2]:.3f}", flush=True)
            if mix == "pseudo" and s == 0 and a.save: torch.save({"state_dict": {k: v.cpu() for k, v in m.state_dict().items()}, "classes": TYPES, "arch": "resnet50"}, a.save)
        R = np.array(R); print(f"[{mix}] train {len(Y)}  G05 acc {R[:, 0].mean():.3f}±{R[:, 0].std():.3f}  F1 {R[:, 1].mean():.3f}±{R[:, 1].std():.3f}  consensus acc {R[:, 2].mean():.3f}±{R[:, 2].std():.3f}", flush=True)

if __name__ == "__main__": main()
