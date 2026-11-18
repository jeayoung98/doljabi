"""10단계: MLP·GRU (11/05) — 정면 학습검증 창, 검증 조각을 바꿔 가며 5번 학습
(--model gru: 같은 입력을 장마다 [위치 46 + 속도 46]으로 펴서 GRU에 넣고, 마지막 장의 상태로 출력. 11/05 추가)

- 데이터: out/train10/front_trainval.npz (prep_train10.py가 만듦, 23점)
- 입력: 위치 30장 + 속도 30장 (속도 = 앞 장과의 차이 × 30). 학습 조각의 평균·표준편차로 맞춤
- 출력: 4시점(3·8·15·30장 뒤) × 23점 × 2 의 변화량 (정답 - 입력 마지막 자세). 채점할 땐 다시 좌표로
- 손실: mse | huber (delta = 몸통 길이 단위). 못 쓰는 정답(mask=False)은 뺌 (8단계 ③)
- 조기 종료: 검증 조각의 몸 17점 MPJPE, 15·30장 뒤(주 점수) 평균이 8번 연속 안 좋아지면 멈추고 가장 좋던 때로
- --flip: 학습 때 창 절반을 좌우로 뒤집음 (x 부호 바꾸고 왼·오른 점 바꿈). 검증은 안 뒤집음
  (11/05 첫 설정 lr 1e-3·1024이 1~2번 만에 외워 버려서 넣음)
- 결과: out/train10/mlp_<이름>/ score.txt, fold_log.csv, oof_pred.npz (창마다 자기 조각이 검증일 때의 예측)
- 조각마다 저장 (11/05, 2시간 학습이 저장 직전 컴퓨터가 꺼져 다 날아간 뒤): 조각 하나가 끝날 때마다 folds/fold<n>.npz에 저장.
  같은 명령을 다시 돌리면 설정·데이터가 같고 멀쩡한 조각은 건너뛰고 남은 조각만 학습. 깨진 파일·설정이 다른 파일은 다시 학습.
  --fresh 는 저장된 조각을 무시하고 5조각 다 새로. 파일은 임시 이름으로 다 쓴 뒤 이름을 바꿔서, 쓰다가 꺼져도 깨진 파일이 진짜 이름으로 안 남음
- --data trainval_p25_front.npz (귀 포함) / trainval_p23_all.npz (비스듬·측면 포함) 등 (11/05):
  학습은 파일의 창 전부(검증 조각 빼고), 조기 종료·채점은 검증 조각의 정면 창만, 23점만.
  oof_pred.npz에는 정면 창·23점만 기본 파일(front_trainval.npz)과 같은 순서로 저장 → 다른 모델과 창마다 맞대 볼 수 있음

실행 (torch는 C:\\ssafy\\ai\\.venv에 있음):
  C:\\ssafy\\ai\\.venv\\Scripts\\python.exe scripts\\continuous2d\\train_mlp.py --loss mse
  C:\\ssafy\\ai\\.venv\\Scripts\\python.exe scripts\\continuous2d\\train_mlp.py --loss huber --delta 0.1
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as fn

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "out" / "train10" / "front_trainval.npz"
BODY, HAND = list(range(17)), list(range(17, 23))
MAIN = [2, 3]  # 15·30장 뒤
PATIENCE, MAX_EPOCH, BATCH = 8, 150, 512  # 11/05: 설정 F가 80번 근처까지 가서 150으로
FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 20, 21, 22, 17, 18, 19]


def flip(a):
    n = a.shape[-2]  # 17 = 손 3점 뺀 몸만, 25 = 귀(왼귀 23 ↔ 오른귀 24) 포함
    idx = FLIP_IDX + [24, 23] if n == 25 else FLIP_IDX[:n]
    b = a[..., idx, :].clone()
    b[..., 0] *= -1
    return b


class MLP(nn.Module):
    def __init__(self, d_in, d_out, hidden=1024, depth=3, drop=0.2):
        super().__init__()
        layers, d = [], d_in
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.GELU(), nn.Dropout(drop)]
            d = hidden
        layers.append(nn.Linear(d, d_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class GRUNet(nn.Module):
    """입력은 MLP와 같은 펼친 특징 (위치 30장 다음 속도 30장). 장마다 다시 묶어서 GRU로"""

    def __init__(self, d_in, d_out, hidden=256, depth=2, drop=0.2, n_t=30):
        super().__init__()
        self.n_t = n_t
        self.gru = nn.GRU(d_in // n_t, hidden, num_layers=depth, batch_first=True, dropout=drop if depth > 1 else 0.0)
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(hidden, d_out)

    def forward(self, x):
        b, half = x.shape[0], x.shape[1] // 2
        seq = torch.cat([x[:, :half].view(b, self.n_t, -1), x[:, half:].view(b, self.n_t, -1)], 2)
        h, _ = self.gru(seq)
        return self.head(self.drop(h[:, -1]))


def features(pos31):
    pos = pos31[:, 1:]
    vel = (pos31[:, 1:] - pos31[:, :-1]) * 30
    return torch.cat([pos.flatten(1), vel.flatten(1)], 1)


def masked_loss(pred, tgt, mask, kind, delta):
    if kind == "mse":
        el = (pred - tgt) ** 2
    else:
        el = fn.huber_loss(pred, tgt, reduction="none", delta=delta)
    el = el.mean((2, 3))
    return (el * mask).sum() / mask.sum().clamp(min=1)


def mpjpe(pred, tgt, mask, joints):
    err = (pred - tgt).norm(dim=-1)[:, :, joints].mean(2)
    return np.array([err[:, h][mask[:, h]].mean().item() for h in range(err.shape[1])])


def run_fold(f, d, args, dev):
    tr, va = d["fold"] != f, (d["fold"] == f) & d["front"]
    pos31 = torch.from_numpy(d["pos31"]).to(dev)
    tgt = torch.from_numpy(d["target"]).to(dev)
    mask = torch.from_numpy(d["mask"]).to(dev)
    x = features(pos31)
    last = pos31[:, -1]
    delta = tgt - last[:, None]
    tri, vai = torch.from_numpy(np.flatnonzero(tr)).to(dev), torch.from_numpy(np.flatnonzero(va)).to(dev)
    if args.flip:
        xf, deltaf = features(flip(pos31)), flip(delta)
        both = torch.cat([x[tri], xf[tri]])
        mu, sd = both.mean(0), both.std(0).clamp(min=1e-6)
        del both
        xf = (xf - mu) / sd
    else:
        mu, sd = x[tri].mean(0), x[tri].std(0).clamp(min=1e-6)
    x = (x - mu) / sd
    torch.manual_seed(args.seed + f)
    net = GRUNet if args.model == "gru" else MLP
    model = net(x.shape[1], delta[0].numel(), args.hidden, args.depth, args.drop).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    shape = delta.shape[1:]
    best, best_ep, best_state, log, bad = 1e9, 0, None, [], 0
    for ep in range(1, MAX_EPOCH + 1):
        model.train()
        perm = tri[torch.randperm(len(tri), device=dev)]
        tl = 0.0
        for b in range(0, len(perm), BATCH):
            idx = perm[b:b + BATCH]
            xb, db = x[idx], delta[idx]
            if args.flip:
                fl = torch.rand(len(idx), device=dev) < 0.5
                xb = torch.where(fl[:, None], xf[idx], xb)
                db = torch.where(fl[:, None, None, None], deltaf[idx], db)
            out = model(xb).view(-1, *shape)
            loss = masked_loss(out, db, mask[idx].float(), args.loss, args.delta)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            pv = model(x[vai]).view(-1, *shape) + last[vai][:, None]
        body = mpjpe(pv[:, :, :23], tgt[vai][:, :, :23], mask[vai], BODY)
        score = body[MAIN].mean()
        log.append((f, ep, tl / len(tri), *body, score))
        if score < best - 1e-5:
            best, best_ep, bad = score, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pv = model(x[vai]).view(-1, *shape) + last[vai][:, None]
    return np.flatnonzero(va), pv.cpu().numpy(), best_ep, log


def save_atomic(path, write):
    """임시 파일에 다 쓰고 디스크에 내린 뒤 이름을 바꿈 → 쓰다가 꺼져도 깨진 파일이 진짜 이름으로 안 남음"""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        write(fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def load_fold(path, cfg, want):
    """저장된 조각 결과. 없거나, 깨졌거나, 설정·데이터·검증 창이 다르면 None (→ 다시 학습)"""
    if not path.exists():
        return None
    try:
        with np.load(path) as z:
            if str(z["cfg"]) != cfg:
                print(f"{path.name}: 설정이나 데이터가 달라서 다시 학습", flush=True)
                return None
            idx, pv, ep, log = z["idx"], z["pv"], int(z["best_ep"]), z["log"]
    except Exception as e:  # 저장 중 꺼져서 깨진 파일 등
        print(f"{path.name}: 파일을 못 읽어서 다시 학습 ({type(e).__name__})", flush=True)
        return None
    if not np.array_equal(idx, want):
        print(f"{path.name}: 검증 창이 달라서 다시 학습", flush=True)
        return None
    return idx, pv, ep, [(int(r[0]), int(r[1]), *map(float, r[2:])) for r in log]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mlp", "gru"], default="mlp")
    ap.add_argument("--loss", choices=["mse", "huber"], default="mse")
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--flip", action="store_true")
    ap.add_argument("--tag", default="", help="결과 폴더 이름 뒤에 붙임 (설정 비교용)")
    ap.add_argument("--data", default="front_trainval.npz", help="out/train10 안의 학습 파일")
    ap.add_argument("--fresh", action="store_true", help="저장된 조각 결과를 무시하고 5조각 다 새로 학습")
    args = ap.parse_args()
    name = (args.loss if args.loss == "mse" else f"huber{args.delta:g}") + (f"_{args.tag}" if args.tag else "")
    out = ROOT / "out" / "train10" / f"{args.model}_{name}"
    fold_dir = out / "folds"
    fold_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data_path = DATA.parent / args.data
    st = data_path.stat()
    # 이 값이 같아야 저장된 조각을 다시 씀 (데이터 파일을 새로 만들면 크기·수정 시각이 바뀜)
    cfg = (f"{args.model} {args.loss} {args.delta} {args.hidden} {args.depth} {args.drop} {args.lr} {args.seed} {args.wd} "
           f"{args.flip} {args.data} {st.st_size} {int(st.st_mtime)} {MAX_EPOCH} {PATIENCE} {BATCH}")
    d = dict(np.load(data_path))
    d.setdefault("front", np.ones(len(d["fold"]), bool))
    oof = np.zeros_like(d["target"])
    logs, eps, t0 = [], [], time.time()
    for f in range(1, 6):
        path = fold_dir / f"fold{f}.npz"
        want = np.flatnonzero((d["fold"] == f) & d["front"])
        got = None if args.fresh else load_fold(path, cfg, want)
        if got is None:
            idx, pv, ep, log = run_fold(f, d, args, dev)
            save_atomic(path, lambda fh: np.savez_compressed(fh, cfg=cfg, idx=idx, pv=pv, best_ep=ep, log=np.array(log, float)))
            how = f"{time.time() - t0:.0f}초"
        else:
            idx, pv, ep, log = got
            how = "저장된 결과 씀"
        oof[idx] = pv
        eps.append(ep)
        logs += log
        print(f"{name} 조각{f}: 가장 좋던 학습 횟수 {ep}, {how}", flush=True)
    fr = d["front"]
    oof = oof[fr][:, :, :23]
    for k in ("target", "mask", "fold"):
        d[k] = d[k][fr]
    d["target"] = d["target"][:, :, :23]
    save_atomic(out / "oof_pred.npz", lambda fh: np.savez_compressed(fh, pred=oof))
    csv = "fold,epoch,train_loss,body3,body8,body15,body30,main\n" + "".join(
        ",".join(f"{v:.5f}" if isinstance(v, float) else str(v) for v in r) + "\n" for r in logs)
    save_atomic(out / "fold_log.csv", lambda fh: fh.write(csv.encode("utf-8-sig")))
    tgt, mask, fold = torch.from_numpy(d["target"]), torch.from_numpy(d["mask"]), d["fold"]
    pred = torch.from_numpy(oof)
    lines = [f"{args.model.upper()} {name} (data {args.data}, hidden {args.hidden}, depth {args.depth}, dropout {args.drop}, lr {args.lr}, wd {args.wd}, "
             f"flip {args.flip}, seed {args.seed}), "
             f"가장 좋던 학습 횟수 {eps}", "MPJPE 몸통 길이 단위, 검증 조각 5개 평균±표준편차 (3·8·15·30장 뒤)"]
    for part, joints in [("몸 17점", BODY), ("손 6점", HAND)]:
        if max(joints) >= tgt.shape[2]:  # 손 3점 뺀 데이터
            continue
        s = np.stack([mpjpe(pred[fold == f], tgt[fold == f], mask[fold == f], joints) for f in range(1, 6)])
        lines.append(f"{part}  " + "  ".join(f"{m:.3f}±{v:.3f}" for m, v in zip(s.mean(0), s.std(0))))
        lines.append(f"{part} 조각별  " + " | ".join(" ".join(f"{x:.3f}" for x in row) for row in s))
    save_atomic(out / "score.txt", lambda fh: fh.write("\n".join(lines).encode("utf-8")))
    print("\n".join(lines))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
