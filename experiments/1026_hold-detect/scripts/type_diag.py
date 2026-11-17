"""종류 분류 진단 (a)·(b) (11/05). 최종 모델을 만드는 게 아니라 '라벨 기준이 모호한지 / 우리와 같은지' 재는 도구다.

모델: ImageNet ResNet50(고치지 않음)으로 크롭 특징 2048개 → 로지스틱 회귀(PyTorch, LBFGS, 종류별 가중치 균형).
      특징은 표준화(훈련 쪽 평균·표준편차). 조절값은 고정(L2 = 1/(2·n), sklearn C=1 과 같은 세기). 튜닝은 방법 고르기에서 한다.
데이터: datasets/_cache/crops/crops.csv
  - 오픈데이터: drop 이 빈 크롭만.
    6종 이름 묶기: jug(s)→jug, crimp, sloper, pinch, pocket/poket→pocket, jib/chip→chip(코딱지).
    Edge 계열은 데이터셋마다 따로(orack:Edge, cai:edge, cseg:ledge). 볼륨·방향·tape·smear·dish 는 뺀다.
  - 우리 사진: 검증셋(탑·번호표 벽 = use dev) 중 종류 평가 대상(type_eval, 다운홀드 아님, 6종)만.
    **테스트셋(갈색띠·분홍노랑 벽 = use test)은 읽지도 않는다.**

(a) 오픈데이터 자기 일관성: 6종 오픈 크롭을 split_group 단위 5-fold 로 나눠, 각 fold 를 검증셋으로 돌아가며 예측(fold 밖 예측).
    비교용으로 묶음을 무시하고 무작위로 나눈 5-fold 도 낸다(같은 장면이 갈리면 얼마나 부풀려지는지).
(b) 오픈데이터 → 우리 벽: 오픈 크롭 전부(6종 + Edge 계열)로 학습 → 검증셋(탑·번호표 벽) 예측.
    같은 실물(phys_id)의 크롭 예측 확률을 평균해 실물 하나에 답 하나. 데이터셋마다 따로 학습한 모델로도
    '그 데이터셋의 원래 이름 → 우리 라벨' 표를 낸다(Edge 등 매핑 근거).

결과: datasets/_cache/type_diag/ (feats.npz, report.txt, a_oof.csv, b_dev.csv)
실행: .venv\\Scripts\\python.exe scripts\\type_diag.py   (특징은 처음 한 번만 뽑고 저장해 둔다)
"""
import collections
import csv
import os
import random
import sys

import numpy as np
import torch
import torchvision
from PIL import Image

CROPS = "C:/ssafy/ai/datasets/_cache/crops"
OUT = "C:/ssafy/ai/datasets/_cache/type_diag"
SIX = ["jug", "crimp", "sloper", "pinch", "pocket", "chip"]
NAME6 = {"jug": "jug", "jugs": "jug", "crimp": "crimp", "sloper": "sloper", "pinch": "pinch",
         "pocket": "pocket", "poket": "pocket", "jib": "chip", "chip": "chip"}
EDGE = {("orack", "Edge"): "orack:Edge", ("cai", "edge"): "cai:edge", ("cseg", "ledge"): "cseg:ledge"}
FOLDS = 5
SEED = 0
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def load_rows():
    rows = list(csv.DictReader(open(os.path.join(CROPS, "crops.csv"), encoding="utf-8-sig")))
    opn, dev = [], []
    for r in rows:
        if r["source"] == "field1026":
            if r["use"] == "dev" and r["type_eval"] == "True" and r["downhold"] != "True" and r["type_final"] in SIX:
                dev.append(r)
            continue                                   # use test(테스트셋)은 여기서 버린다
        if r["drop"]:
            continue
        lab = NAME6.get(r["cls"].lower()) or EDGE.get((r["source"], r["cls"]))
        if lab:
            r["label"] = lab
            opn.append(r)
    return opn, dev


@torch.no_grad()
def features(paths, dev):
    cache = os.path.join(OUT, "feats.npz")
    have = {}
    if os.path.exists(cache):
        z = np.load(cache)                                   # 경로는 문자열 배열로 저장해 pickle 을 쓰지 않는다
        have = dict(zip(z["paths"].tolist(), z["feats"]))
    need = [p for p in paths if p not in have]
    if need:
        say(f"특징 뽑기: {len(need)}개 (이미 있음 {len(have)})")
        w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
        m = torchvision.models.resnet50(weights=w)
        m.fc = torch.nn.Identity()
        m.eval().to(dev)
        mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
        for s in range(0, len(need), 256):
            batch = need[s:s + 256]
            x = torch.stack([torch.from_numpy(np.asarray(Image.open(os.path.join(CROPS, p)).convert("RGB"),
                                                         dtype=np.float32) / 255).permute(2, 0, 1) for p in batch]).to(dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                f = m((x - mean) / std).float().cpu().numpy()
            for p, v in zip(batch, f):
                have[p] = v.astype(np.float16)
            if (s // 256) % 20 == 0:
                say(f"  {s + len(batch)}/{len(need)}")
        keys = sorted(have)
        np.savez(cache, paths=np.array(keys, dtype=str), feats=np.stack([have[k] for k in keys]))
    return np.stack([have[p] for p in paths]).astype(np.float32)


def fit(X, y, n_cls, dev):
    """로지스틱 회귀. 반환: 예측 함수(X -> 확률)."""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xt = torch.tensor((X - mu) / sd, device=dev)
    yt = torch.tensor(y, device=dev)
    cnt = np.bincount(y, minlength=n_cls).astype(np.float32)
    wcls = torch.tensor(np.where(cnt > 0, len(y) / (n_cls * np.maximum(cnt, 1)), 0), device=dev)
    W = torch.zeros(X.shape[1], n_cls, device=dev, requires_grad=True)
    b = torch.zeros(n_cls, device=dev, requires_grad=True)
    lam = 1.0 / (2 * len(y))
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=300, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Xt @ W + b, yt, weight=wcls) + lam * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    Wd, bd = W.detach(), b.detach()

    def predict(Xn):
        with torch.no_grad():
            z = torch.tensor((Xn - mu) / sd, device=dev) @ Wd + bd
            return torch.softmax(z, 1).cpu().numpy()
    return predict


def group_folds(groups, k, seed):
    """묶음 단위로 k 개 fold. 큰 묶음부터 지금 가장 작은 fold 에 넣는다."""
    size = collections.Counter(groups)
    order = sorted(size, key=lambda g: (-size[g], g))
    fold_of, load = {}, [0] * k
    for g in order:
        f = min(range(k), key=lambda i: (load[i], i))
        fold_of[g] = f
        load[f] += size[g]
    return np.array([fold_of[g] for g in groups])


def metrics(y, p, names):
    k = len(names)
    cm = np.zeros((k, k), int)
    for a, b in zip(y, p):
        cm[a, b] += 1
    acc = np.trace(cm) / max(cm.sum(), 1)
    f1s = []
    for i in range(k):
        tp = cm[i, i]
        prec = tp / max(cm[:, i].sum(), 1)
        rec = tp / max(cm[i].sum(), 1)
        f1s.append(0 if tp == 0 else 2 * prec * rec / (prec + rec))
    present = [i for i in range(k) if cm[i].sum() > 0]
    return acc, float(np.mean([f1s[i] for i in present])), cm, f1s


def show_cm(cm, rows, cols, title):
    say(title)
    say("  " + "정답\\예측".ljust(12) + "".join(c[:10].rjust(11) for c in cols) + "     개수  맞힘%")
    for i, r in enumerate(rows):
        n = cm[i].sum()
        hit = cm[i, cols.index(r)] / n * 100 if (n and r in cols) else 0
        say("  " + r[:12].ljust(12) + "".join(str(v).rjust(11) for v in cm[i]) + f"{n:9d}  {hit:5.1f}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.makedirs(OUT, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    opn, dv = load_rows()
    say(f"오픈 크롭 {len(opn)} {dict(collections.Counter(r['label'] for r in opn))}")
    say(f"검증셋(탑·번호표 벽) 크롭 {len(dv)}, 실물 {len({r['phys_id'] for r in dv})}")
    Xo = features([r["crop"] for r in opn], dev)
    Xd = features([r["crop"] for r in dv], dev)

    # ---------------- (a) ----------------
    six_idx = [i for i, r in enumerate(opn) if r["label"] in SIX]
    ya = np.array([SIX.index(opn[i]["label"]) for i in six_idx])
    Xa = Xo[six_idx]
    ga = [opn[i]["split_group"] for i in six_idx]
    src = np.array([opn[i]["source"] for i in six_idx])
    res = {}
    for mode in ("group", "random"):
        folds = group_folds(ga, FOLDS, SEED) if mode == "group" else np.random.RandomState(SEED).randint(0, FOLDS, len(ya))
        oof = np.zeros(len(ya), int)
        for f in range(FOLDS):
            tr, te = folds != f, folds == f
            pred = fit(Xa[tr], ya[tr], len(SIX), dev)
            oof[te] = pred(Xa[te]).argmax(1)
        res[mode] = (oof, folds)
    say("\n========== (a) 오픈데이터 자기 일관성 (6종, fold 밖 예측) ==========")
    for mode, title in (("group", "묶음(split_group) 단위로 나눔 ← 이게 진짜 점수"), ("random", "참고: 묶음 무시하고 무작위로 나눔(같은 장면이 갈림)")):
        acc, mf1, cm, f1s = metrics(ya, res[mode][0], SIX)
        say(f"[{title}] 정확도 {acc*100:.1f}%, Macro F1 {mf1:.3f}")
    acc, mf1, cm, f1s = metrics(ya, res["group"][0], SIX)
    show_cm(cm, SIX, SIX, "(a) 혼동행렬 (묶음 단위)")
    say("  출처별 정확도(묶음 단위): " + ", ".join(
        f"{s} {np.mean(res['group'][0][src == s] == ya[src == s])*100:.1f}% (n={int((src == s).sum())})" for s in ("v2", "orack", "cai", "cseg", "test1")))
    say("  ※ cai 는 통째로 한 묶음이라, cai 점수는 다른 데이터셋으로 배운 모델이 cai 를 맞힌 것이다.")
    with open(os.path.join(OUT, "a_oof.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["crop", "source", "split_group", "fold", "label", "pred_group", "pred_random"])
        for j, i in enumerate(six_idx):
            w.writerow([opn[i]["crop"], opn[i]["source"], ga[j], res["group"][1][j], SIX[ya[j]], SIX[res["group"][0][j]], SIX[res["random"][0][j]]])

    # ---------------- (b) ----------------
    say("\n========== (b) 오픈데이터 → 검증셋(탑·번호표 벽), 실물 단위 ==========")
    names_b = SIX + sorted(set(EDGE.values()))
    yb = np.array([names_b.index(r["label"]) for r in opn])
    pred = fit(Xo, yb, len(names_b), dev)
    P = pred(Xd)
    phys = collections.defaultdict(list)
    for i, r in enumerate(dv):
        phys[r["phys_id"]].append(i)
    truth = {p: dv[ix[0]]["type_final"] for p, ix in phys.items()}
    wall = {p: dv[ix[0]]["struct"] for p, ix in phys.items()}
    pp = {p: P[ix].mean(0) for p, ix in phys.items()}
    keys = sorted(phys)
    yt = np.array([SIX.index(truth[p]) for p in keys])
    yp_all = np.array([pp[p].argmax() for p in keys])
    yp6 = np.array([pp[p][:6].argmax() for p in keys])                 # Edge 계열을 빼고 6종 중에서 고르게 한 것
    for lab, yp in (("6종 + Edge 계열 중 하나", yp_all), ("6종 안에서만 고르게", yp6)):
        acc = np.mean(yp == yt)
        _, mf1, _, _ = metrics(yt, np.where(yp < 6, yp, 0) if lab.startswith("6종 +") else yp, SIX)
        say(f"[{lab}] 실물 {len(keys)}개 정확도 {acc*100:.1f}%, Macro F1(6종) {mf1:.3f}")
    for wname in ("tower", "number"):
        m = np.array([wall[p] == wname for p in keys])
        say(f"  {wname} 벽: 실물 {m.sum()}개 정확도(6종 안에서) {np.mean(yp6[m] == yt[m])*100:.1f}%")
    cm = np.zeros((6, len(names_b)), int)
    for a, b in zip(yt, yp_all):
        cm[a, b] += 1
    show_cm(cm, SIX, names_b, "(b) 우리 라벨(행) × 모델 예측(열), 실물 단위")
    # 크롭 단위(참고)
    yc = np.array([SIX.index(r["type_final"]) for r in dv])
    say(f"  참고: 크롭 {len(dv)}개 단위 정확도(6종 안에서) {np.mean(P[:, :6].argmax(1) == yc)*100:.1f}%")
    with open(os.path.join(OUT, "b_dev.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["phys_id", "wall", "our_label", "pred", "pred_6"] + names_b)
        for p in keys:
            w.writerow([p, wall[p], truth[p], names_b[pp[p].argmax()], SIX[pp[p][:6].argmax()]] + [f"{v:.3f}" for v in pp[p]])

    # 데이터셋마다 따로: 그 데이터셋의 원래 이름 → 우리 라벨
    say("\n----- (b) 데이터셋마다 따로 학습: 그 데이터셋 이름으로 예측된 우리 홀드의 우리 라벨 (실물 단위) -----")
    for s in ("v2", "orack", "cai", "cseg"):
        idx = [i for i, r in enumerate(opn) if r["source"] == s]
        cls = sorted({opn[i]["cls"] for i in idx})
        y = np.array([cls.index(opn[i]["cls"]) for i in idx])
        P2 = fit(Xo[idx], y, len(cls), dev)(Xd)
        tab = collections.defaultdict(collections.Counter)
        for p, ix in phys.items():
            tab[cls[P2[ix].mean(0).argmax()]][truth[p]] += 1
        say(f"[{s}] 학습 크롭 {len(idx)}, 클래스 {cls}")
        for c in cls:
            if tab[c]:
                say(f"   {s} '{c}' 로 예측 {sum(tab[c].values()):3d}개 → 우리 라벨 " + ", ".join(f"{k} {v}" for k, v in tab[c].most_common()))
    with open(os.path.join(OUT, "report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG))
    say(f"\n결과: {OUT}")


if __name__ == "__main__":
    main()
