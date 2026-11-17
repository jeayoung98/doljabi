"""종류 진단 (a)·(b)를 ResNet50 미세조정으로 다시 잰다 (11/05).

type_diag.py(고정 특징 + 선형)가 기준선 수준이라, '라벨이 모호한지 vs 방법이 약한지'를 가르려고 더 강한 방법으로 같은 질문을 다시 잰다.
- 데이터·나누기·평가는 type_diag.py 와 같다(같은 함수를 가져다 쓴다). 테스트셋(갈색띠·분홍노랑 벽)은 읽지 않는다.
- 모델: ImageNet ResNet50 전체 미세조정. 마지막 층만 새로.
  - AdamW(몸통 1e-4, 마지막 층 1e-3, weight decay 1e-4), 코사인 학습률, AMP, batch 64.
  - 에폭은 EPOCHS 로 고정한다. 검증셋으로 에폭을 고르지 않는다(고르면 그 점수가 부풀려진다).
  - 종류별 가중치 균형 cross-entropy.
  - 학습 때만 증강: RandomResizedCrop(scale 0.6~1), 좌우 반전, 약한 색 흔들기. 평가는 크롭 그대로.
- (a) split_group 단위 5-fold, fold 밖 예측. (b) 오픈 크롭 전부(6종 + Edge 계열)로 학습 → 검증셋(탑·번호표 벽), 실물 단위.

- 이어하기(11/05, 학습 중 컴퓨터가 꺼져 2시간치를 잃은 뒤 추가):
  - (a) fold 하나, (b) 학습 하나가 끝날 때마다 예측 확률을 datasets/_cache/type_diag/ft_parts/ 에 저장한다(--quick 은 ft_parts_quick).
  - 다시 실행하면 저장된 것은 건너뛰고 남은 것만 학습한다. 다만 훈련 크롭·라벨·예측할 크롭·에폭이 그대로일 때만 다시 쓴다(아니면 다시 학습).
  - fold 마다 시드를 따로 고정해서, 끊겼다 이어 돌려도 한 번에 돌린 것과 같은 조건이다.
  - 처음부터 다시 하려면 ft_parts 폴더를 지우고 실행한다.

- 방법 고르기 비교 옵션(11/05, (a)로 먼저 거르고 남은 것만 검증셋(탑·번호표 벽)으로 확인):
  --tag 이름          결과 파일·저장 폴더 이름 뒤에 _이름 을 붙인다(기본 설정 결과를 덮지 않게).
  --crops 폴더        다른 여백으로 만든 크롭 폴더(make_crop.py --pad --out). 크롭 목록·묶음은 같아야 한다.
  --no-collage        훈련에서 v2 콜라주 크롭을 뺀다. 평가 크롭은 그대로 둔다(같은 크롭으로 비교).
  --group-weight      큰 묶음(split_group)을 덜 뽑는다. 크롭마다 1/sqrt(묶음 크기) 비율로 뽑고, 종류 가중치도 그 비율로 맞춘다.
  --no-class-weight   종류별 가중치 없이 학습한다.
  --only-a            (b)는 건너뛴다.
  - 평가는 6종 전체와 '벽 사진만(콜라주 제외)'을 같이 낸다. 우리가 분류할 건 벽 사진이라 벽 사진만 쪽을 주로 본다.
  - --tag 가 있으면 기본 설정 결과(a_oof_ft.csv)와 같은 크롭끼리 짝지어 차이와 묶음 단위 붓스트랩 95% 구간을 낸다.
    이 구간은 데이터 흔들림만 담는다. 학습 무작위성(시드)에 따른 흔들림은 따로다.

결과: datasets/_cache/type_diag/report_ft.txt, a_oof_ft.csv, b_dev_ft.csv
실행: .venv\\Scripts\\python.exe scripts\\type_diag_ft.py [--quick]   (--quick: 각 학습을 1에폭·데이터 일부로 빨리 시험)
  - 다른 GPU 학습과 동시에 돌리지 않는다(11/05 같이 돌리다 GPU 메모리 8.2GB 중 7.9GB 찬 상태에서 컴퓨터가 꺼졌다).
"""
import collections
import csv
import hashlib
import os
import sys
import time

import numpy as np
import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import type_diag as td  # noqa: E402

EPOCHS = 5
BATCH = 64
QUICK = "--quick" in sys.argv
EPOCHS_RUN = 1 if QUICK else EPOCHS


def opt(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


TAG = opt("--tag", "")
SUF = f"_{TAG}" if TAG else ""
if opt("--crops"):
    td.CROPS = os.path.abspath(opt("--crops")).replace("\\", "/")
NO_COLLAGE = "--no-collage" in sys.argv
GROUP_W = "--group-weight" in sys.argv
NO_CLASS_W = "--no-class-weight" in sys.argv
ONLY_A = "--only-a" in sys.argv
CONF = " ".join(x for x in (f"crops={td.CROPS}" if opt("--crops") else "", "group_w" * GROUP_W,
                            "no_class_w" * NO_CLASS_W) if x)   # 기본 설정이면 빈 문자열(예전 저장본과 같은 조건)
PARTS = os.path.join(td.OUT, ("ft_parts_quick" if QUICK else "ft_parts") + SUF)
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
TRAIN_TF = T.Compose([T.RandomResizedCrop(224, scale=(0.6, 1.0), ratio=(0.8, 1.25)), T.RandomHorizontalFlip(),
                      T.ColorJitter(0.2, 0.2, 0.2, 0.02), T.ToTensor(), T.Normalize(MEAN, STD)])
EVAL_TF = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])


class Crops(Dataset):
    def __init__(self, paths, labels, tf):
        self.root, self.paths, self.labels, self.tf = td.CROPS, paths, labels, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(os.path.join(self.root, self.paths[i])).convert("RGB")
        return self.tf(img), self.labels[i]


def train(paths, labels, groups, n_cls, dev, tag):
    y = np.array(labels)
    if GROUP_W:
        size = collections.Counter(groups)
        sw = np.array([1 / np.sqrt(size[g]) for g in groups])   # 뽑히는 비율
    else:
        sw = np.ones(len(y))
    cnt = np.bincount(y, weights=sw, minlength=n_cls)            # (뽑히는 비율로 센) 종류별 양
    wcls = None if NO_CLASS_W else torch.tensor(
        np.where(cnt > 0, sw.sum() / (n_cls * np.maximum(cnt, 1e-12)), 0), dtype=torch.float32, device=dev)
    sampler = (torch.utils.data.WeightedRandomSampler(torch.as_tensor(sw, dtype=torch.double), len(y), replacement=True)
               if GROUP_W else None)
    m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    m.fc = torch.nn.Linear(m.fc.in_features, n_cls)
    m.to(dev)
    head = list(m.fc.parameters())
    body = [p for n, p in m.named_parameters() if not n.startswith("fc.")]
    opt = torch.optim.AdamW([{"params": body, "lr": 1e-4}, {"params": head, "lr": 1e-3}], weight_decay=1e-4)
    dl = DataLoader(Crops(paths, labels, TRAIN_TF), batch_size=BATCH, shuffle=sampler is None, sampler=sampler,
                    num_workers=6, pin_memory=True, drop_last=True, persistent_workers=True)
    epochs = EPOCHS_RUN
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[1e-4, 1e-3], total_steps=epochs * len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    t0 = time.time()
    for ep in range(epochs):
        m.train()
        tot, n = 0.0, 0
        for x, t in dl:
            x, t = x.to(dev, non_blocking=True), t.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
                loss = torch.nn.functional.cross_entropy(m(x), t, weight=wcls)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(t)
            n += len(t)
        td.say(f"    [{tag}] 에폭 {ep + 1}/{epochs} 학습 손실 {tot / n:.3f} ({time.time() - t0:.0f}초)")
    m.eval()
    return m


@torch.no_grad()
def predict(m, paths, dev):
    dl = DataLoader(Crops(paths, [0] * len(paths), EVAL_TF), batch_size=128, shuffle=False, num_workers=6)
    out = []
    for x, _ in dl:
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            out.append(torch.softmax(m(x.to(dev)).float(), 1).cpu().numpy())
    return np.concatenate(out)


def signature(train_paths, train_labels, pred_paths, n_cls):
    """이 학습·예측의 조건(훈련 크롭·라벨, 예측할 크롭, 종류 수, 에폭, 비교 옵션)을 한 줄로 요약한다."""
    h = hashlib.sha1()
    for part in (train_paths, train_labels, pred_paths, [n_cls, EPOCHS_RUN]) + (([CONF],) if CONF else ()):
        h.update(("\n".join(str(x) for x in part) + "\0").encode("utf-8"))
    return h.hexdigest()


def part_path(name):
    return os.path.join(PARTS, name + ".npz")


def save_part(name, sig, prob):
    """임시 파일에 쓰고 바꿔 단다. 쓰는 도중 꺼져도 깨진 파일이 남지 않는다."""
    os.makedirs(PARTS, exist_ok=True)
    tmp = part_path(name) + ".tmp"
    with open(tmp, "wb") as fh:
        np.savez(fh, sig=np.array(sig), prob=prob.astype(np.float32))
    os.replace(tmp, part_path(name))


def load_part(name, sig, n_rows):
    """저장된 예측이 있고 조건이 같으면 확률을, 아니면 None(다시 학습)."""
    if not os.path.exists(part_path(name)):
        return None
    with np.load(part_path(name)) as z:  # 문자열·숫자 배열만 저장해서 pickle 없이 읽힌다
        if str(z["sig"]) != sig or len(z["prob"]) != n_rows:
            td.say(f"    {name}: 저장된 결과가 지금 데이터·설정과 달라서 다시 학습")
            return None
        return z["prob"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.benchmark = True
    opn, dv = td.load_rows()
    if QUICK:
        rs = np.random.RandomState(0)
        opn = [opn[i] for i in sorted(rs.choice(len(opn), 4000, replace=False))]
    td.say(f"[미세조정{' 빠른 시험' if QUICK else ''}] 오픈 크롭 {len(opn)}, 검증셋(탑·번호표 벽) 크롭 {len(dv)}, 에폭 {1 if QUICK else EPOCHS}")
    t_all = time.time()

    # (a)
    six_idx = [i for i, r in enumerate(opn) if r["label"] in td.SIX]
    paths = [opn[i]["crop"] for i in six_idx]
    ya = np.array([td.SIX.index(opn[i]["label"]) for i in six_idx])
    ga = [opn[i]["split_group"] for i in six_idx]
    src = np.array([opn[i]["source"] for i in six_idx])
    collage = np.array([bool(opn[i]["tile"]) for i in six_idx])     # v2 콜라주(제품 사진) 크롭
    folds = td.group_folds(ga, td.FOLDS, td.SEED)
    oof = np.zeros(len(ya), int)
    for f in range(td.FOLDS):
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        if NO_COLLAGE:
            tr = tr[~collage[tr]]
        tr_paths, te_paths = [paths[i] for i in tr], [paths[i] for i in te]
        sig = signature(tr_paths, ya[tr].tolist(), te_paths, len(td.SIX))
        prob = load_part(f"a_fold{f + 1}", sig, len(te))
        if prob is not None:
            td.say(f"  (a) fold {f + 1}/{td.FOLDS}: 저장된 결과 사용 ({part_path(f'a_fold{f + 1}')})")
        else:
            td.say(f"  (a) fold {f + 1}/{td.FOLDS}: 훈련 {len(tr)}, 검증 {len(te)}")
            torch.manual_seed(td.SEED + f)
            np.random.seed(td.SEED + f)
            m = train(tr_paths, ya[tr].tolist(), [ga[i] for i in tr], len(td.SIX), dev, f"a{f + 1}")
            prob = predict(m, te_paths, dev)
            save_part(f"a_fold{f + 1}", sig, prob)
            del m
            torch.cuda.empty_cache()
        oof[te] = prob.argmax(1)
    name = f" [{TAG}]" if TAG else ""
    td.say(f"\n========== (a) 미세조정{name}: 오픈데이터 자기 일관성 (6종, 묶음 단위 5-fold) ==========")
    acc, mf1, cm, _ = td.metrics(ya, oof, td.SIX)
    td.say(f"6종 전체 {len(ya)}개: 정확도 {acc * 100:.1f}%, Macro F1 {mf1:.3f}"
           f"  (고정 특징+선형: 37.1% / 0.311, 무조건 jug: {np.mean(ya == 0) * 100:.1f}%)")
    wl = ~collage
    acc_w, mf1_w, cm_w, _ = td.metrics(ya[wl], oof[wl], td.SIX)
    td.say(f"벽 사진만(콜라주 제외) {wl.sum()}개: 정확도 {acc_w * 100:.1f}%, Macro F1 {mf1_w:.3f}"
           f"  (무조건 jug: {np.mean(ya[wl] == 0) * 100:.1f}%)")
    td.show_cm(cm, td.SIX, td.SIX, "(a) 혼동행렬, 6종 전체")
    td.show_cm(cm_w, td.SIX, td.SIX, "(a) 혼동행렬, 벽 사진만")
    by_src = [f"{s} {np.mean(oof[src == s] == ya[src == s]) * 100:.1f}% (n={int((src == s).sum())})"
              for s in ("v2", "orack", "cai", "cseg", "test1") if (src == s).any()]
    if collage.any():
        by_src.append(f"v2 콜라주 {np.mean(oof[collage] == ya[collage]) * 100:.1f}% (n={int(collage.sum())})")
    td.say("  출처별: " + ", ".join(by_src))
    with open(os.path.join(td.OUT, f"a_oof_ft{SUF}.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["crop", "source", "split_group", "fold", "label", "pred"])
        for j in range(len(ya)):
            w.writerow([paths[j], src[j], ga[j], folds[j], td.SIX[ya[j]], td.SIX[oof[j]]])
    if TAG and not QUICK:
        compare_with_base(paths, ya, ga, oof, wl)

    if ONLY_A:
        td.say("\n(b)는 건너뜀(--only-a)")
    else:
        run_b(opn, dv, dev)
    td.say(f"\n전체 {time.time() - t_all:.0f}초")
    if not QUICK:
        with open(os.path.join(td.OUT, f"report_ft{SUF}.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(td.LOG))


def boot_stats(counts, wts):
    """counts: 묶음별 (정답, 예측) 개수 G x 6 x 6, wts: B x G 묶음 가중치 → 정확도 B개, Macro F1 B개 (td.metrics 와 같은 정의)."""
    cm = np.tensordot(wts, counts, axes=(1, 0))                  # B x 6 x 6
    tp = np.einsum("bii->bi", cm)
    acc = tp.sum(1) / np.maximum(cm.sum((1, 2)), 1)
    prec = tp / np.maximum(cm.sum(1), 1)
    rec = tp / np.maximum(cm.sum(2), 1)
    f1 = np.where(tp > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    present = cm.sum(2) > 0
    return acc, (f1 * present).sum(1) / np.maximum(present.sum(1), 1)


def compare_with_base(paths, ya, ga, oof, wl):
    """기본 설정(a_oof_ft.csv)과 같은 크롭끼리 짝지어 비교. 묶음 단위 붓스트랩 2000번."""
    base = os.path.join(td.OUT, "a_oof_ft.csv")
    if not os.path.exists(base):
        td.say("  기본 설정 결과(a_oof_ft.csv)가 없어 짝 비교를 못 한다")
        return
    with open(base, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if [r["crop"] for r in rows] != list(paths) or [td.SIX.index(r["label"]) for r in rows] != ya.tolist():
        td.say("  기본 설정 결과와 크롭·라벨 목록이 달라 짝 비교를 못 한다")
        return
    pb = np.array([td.SIX.index(r["pred"]) for r in rows])
    ug, gi = np.unique(np.array(ga), return_inverse=True)
    rs = np.random.RandomState(0)
    wts = np.stack([np.bincount(rs.randint(0, len(ug), len(ug)), minlength=len(ug)) for _ in range(2000)]).astype(float)
    one = np.ones((1, len(ug)))
    td.say(f"\n  기본 설정(여백 20%, 콜라주 넣음, 묶음 가중치 없음, 종류 가중치 있음)과 짝 비교 [{TAG}], "
           f"묶음 {len(ug)}개 붓스트랩 95% 구간")
    td.say("  (데이터 흔들림만 담은 구간이다. 학습 시드에 따른 흔들림은 따로 있다.)")
    for title, mask in (("6종 전체", np.ones(len(ya), bool)), ("벽 사진만", wl)):
        cn, cb = np.zeros((len(ug), 6, 6)), np.zeros((len(ug), 6, 6))
        np.add.at(cn, (gi[mask], ya[mask], oof[mask]), 1)
        np.add.at(cb, (gi[mask], ya[mask], pb[mask]), 1)
        (an, fn), (ab, fb) = boot_stats(cn, one), boot_stats(cb, one)
        (an_s, fn_s), (ab_s, fb_s) = boot_stats(cn, wts), boot_stats(cb, wts)
        da, df = (an_s - ab_s) * 100, fn_s - fb_s
        td.say(f"  {title}: 정확도 {ab[0] * 100:.1f}% → {an[0] * 100:.1f}% ({(an - ab)[0] * 100:+.1f}%p, "
               f"{np.percentile(da, 2.5):+.1f} ~ {np.percentile(da, 97.5):+.1f}), "
               f"Macro F1 {fb[0]:.3f} → {fn[0]:.3f} ({(fn - fb)[0]:+.3f}, "
               f"{np.percentile(df, 2.5):+.3f} ~ {np.percentile(df, 97.5):+.3f})")


def run_b(opn, dv, dev):
    names_b = td.SIX + sorted(set(td.EDGE.values()))
    if NO_COLLAGE:
        opn = [r for r in opn if not r["tile"]]
    yb = [names_b.index(r["label"]) for r in opn]
    b_train, b_pred = [r["crop"] for r in opn], [r["crop"] for r in dv]
    sig = signature(b_train, yb, b_pred, len(names_b))
    P = load_part("b", sig, len(dv))
    if P is not None:
        td.say(f"\n  (b) 저장된 결과 사용 ({part_path('b')})")
    else:
        td.say(f"\n  (b) 오픈 크롭 {len(opn)}개로 학습")
        torch.manual_seed(td.SEED + 100)
        np.random.seed(td.SEED + 100)
        m = train(b_train, yb, [r["split_group"] for r in opn], len(names_b), dev, "b")
        P = predict(m, b_pred, dev)
        save_part("b", sig, P)
        del m
        torch.cuda.empty_cache()
    phys = collections.defaultdict(list)
    for i, r in enumerate(dv):
        phys[r["phys_id"]].append(i)
    keys = sorted(phys)
    truth = {p: dv[phys[p][0]]["type_final"] for p in keys}
    wall = {p: dv[phys[p][0]]["struct"] for p in keys}
    pp = {p: P[phys[p]].mean(0) for p in keys}
    yt = np.array([td.SIX.index(truth[p]) for p in keys])
    yp_all = np.array([pp[p].argmax() for p in keys])
    yp6 = np.array([pp[p][:6].argmax() for p in keys])
    name = f" [{TAG}]" if TAG else ""
    td.say(f"\n========== (b) 미세조정{name}: 오픈데이터 → 검증셋(탑·번호표 벽), 실물 단위 ==========")
    _, mf1, _, _ = td.metrics(yt, yp6, td.SIX)
    td.say(f"6종 안에서: 실물 {len(keys)}개 정확도 {np.mean(yp6 == yt) * 100:.1f}%, Macro F1 {mf1:.3f}"
           f"  (고정 특징+선형: 44.1% / 0.242, 무조건 jug: {np.mean(yt == 0) * 100:.1f}%)")
    td.say(f"6종 + Edge 계열 중 하나: 정확도 {np.mean(yp_all == yt) * 100:.1f}%")
    for wn in ("tower", "number"):
        k = np.array([wall[p] == wn for p in keys])
        td.say(f"  {wn} 벽: 실물 {k.sum()}개 정확도(6종 안에서) {np.mean(yp6[k] == yt[k]) * 100:.1f}%")
    cm = np.zeros((6, len(names_b)), int)
    for a, b in zip(yt, yp_all):
        cm[a, b] += 1
    td.show_cm(cm, td.SIX, names_b, "(b) 우리 라벨(행) × 모델 예측(열), 실물 단위")
    yc = np.array([td.SIX.index(r["type_final"]) for r in dv])
    td.say(f"  참고: 크롭 {len(dv)}개 단위 정확도(6종 안에서) {np.mean(P[:, :6].argmax(1) == yc) * 100:.1f}%")
    with open(os.path.join(td.OUT, f"b_dev_ft{SUF}.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["phys_id", "wall", "our_label", "pred", "pred_6"] + names_b)
        for p in keys:
            w.writerow([p, wall[p], truth[p], names_b[pp[p].argmax()], td.SIX[pp[p][:6].argmax()]]
                       + [f"{v:.3f}" for v in pp[p]])


if __name__ == "__main__":
    main()
