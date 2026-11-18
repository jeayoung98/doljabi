"""13단계: 뼈대만 vs 뼈대+홀드 (11/10) — MLP 설정 F 그대로, 입력에 홀드 특징만 더함

- 뼈대 입력·정답·손실·조기 종료·좌우 뒤집기는 train_mlp.py (10단계 설정 F)와 같음:
  512×2, dropout 0.5, weight decay 1e-2, lr 1e-4, Huber 0.1, batch 512, 조기 종료 8번, 최대 150번
- --hold on: 창마다 홀드 특징 (hold_features.py, (4 손발, 14 후보, 8)) 을 펼쳐서 뼈대 특징 뒤에 붙임
  좌우 뒤집을 때 홀드 특징도 dx 부호를 바꾸고 손발 순서를 [오른손, 왼손, 오른발, 왼발]로 바꿈
- --set human16: 사람 라벨 맵이 있는 16개 영상의 창만 (학습·검증 모두) / full: 맵이 있는 창 전부에서
  카메라가 움직인 ㅇㄹㄹ3 과 벽 사진이 없는 20250501_165005 를 뺀 것. 뼈대만도 같은 창으로 돌려야 비교가 공정함
- 검증 조각 5개 (나눔표 v6 fold). 조각이 끝날 때마다 folds/에 저장, 같은 명령을 다시 돌리면 끝난 조각은 건너뜀

결과: out/train13/<set>_<hold|bone>_s<seed>/ oof_pred.npz (그 창 묶음 순서, idx = front_trainval 번호), fold_log.csv, score.txt
실행: C:\\ssafy\\ai\\.venv\\Scripts\\python.exe scripts\\continuous2d\\train_hold.py --set human16 --hold on --seed 0
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_mlp import BATCH, BODY, MAIN, MAX_EPOCH, MLP, PATIENCE, features, flip, masked_loss, mpjpe  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
T10 = ROOT / "out" / "train10"
HM = ROOT / "out" / "hold_maps"
OUT = ROOT / "out" / "train13"
DROP = {"ㅇㄹㄹ3", "20250501_165005"}
LIMB_FLIP = [1, 0, 3, 2]


def select(d, hf, name):
    vids = [Path(str(v)).stem for v in d["vids"]]
    stem = np.array([vids[i] for i in d["vid"]])
    ok = hf["has_map"] & ~np.isin(stem, list(DROP))
    if name == "human16":
        ok &= np.char.startswith(hf["src"].astype(str), "사람")
    return np.flatnonzero(ok)


def hold_flip(h):
    g = h[:, LIMB_FLIP].clone()
    g[..., 0] *= -1
    return g


def save_atomic(path, write):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        write(fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def run_fold(f, pos31, tgt, mask, fold, hold, args, dev):
    tri = torch.from_numpy(np.flatnonzero(fold != f)).to(dev)
    vai = torch.from_numpy(np.flatnonzero(fold == f)).to(dev)
    x = features(pos31)
    last = pos31[:, -1]
    delta = tgt - last[:, None]
    xf, deltaf = features(flip(pos31)), flip(delta)
    if hold is not None:
        x = torch.cat([x, hold.flatten(1)], 1)
        xf = torch.cat([xf, hold_flip(hold).flatten(1)], 1)
    both = torch.cat([x[tri], xf[tri]])
    mu, sd = both.mean(0), both.std(0)
    # 학습 조각에서 늘 0인 칸(예: 같은 색 후보 10번째 자리가 한 번도 안 찬 경우)을 1e-6으로 나누면 검증에서 값이 터짐 → 1로 둠
    sd = torch.where(sd < 1e-3, torch.ones_like(sd), sd)
    del both
    x, xf = (x - mu) / sd, (xf - mu) / sd
    torch.manual_seed(args.seed + f)
    model = MLP(x.shape[1], delta[0].numel(), 512, 2, 0.5).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
    shape = delta.shape[1:]
    best, best_ep, best_state, log, bad = 1e9, 0, None, [], 0
    for ep in range(1, MAX_EPOCH + 1):
        model.train()
        perm = tri[torch.randperm(len(tri), device=dev)]
        tl = 0.0
        for b in range(0, len(perm), BATCH):
            idx = perm[b:b + BATCH]
            fl = torch.rand(len(idx), device=dev) < 0.5
            xb = torch.where(fl[:, None], xf[idx], x[idx])
            db = torch.where(fl[:, None, None, None], deltaf[idx], delta[idx])
            loss = masked_loss(model(xb).view(-1, *shape), db, mask[idx].float(), "huber", 0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            pv = model(x[vai]).view(-1, *shape) + last[vai][:, None]
        body = mpjpe(pv[:, :, :23], tgt[vai][:, :, :23], mask[vai], BODY)
        score = body[MAIN].mean()
        log.append((f, ep, tl / len(tri), *map(float, body), float(score)))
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
    return vai.cpu().numpy(), pv.cpu().numpy(), best_ep, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["human16", "full"], required=True)
    ap.add_argument("--hold", choices=["on", "off"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    name = f"{args.set}_{'hold' if args.hold == 'on' else 'bone'}_s{args.seed}"
    out = OUT / name
    (out / "folds").mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = np.load(T10 / "front_trainval.npz")
    hf = np.load(HM / "hold_feat.npz")
    idx = select(d, hf, args.set)
    pos31 = torch.from_numpy(d["pos31"][idx]).to(dev)
    tgt = torch.from_numpy(d["target"][idx]).to(dev)
    mask = torch.from_numpy(d["mask"][idx]).to(dev)
    fold = d["fold"][idx]
    hold = torch.from_numpy(hf["feat"][idx]).to(dev) if args.hold == "on" else None
    oof = np.zeros(tgt.shape, np.float32)
    eps, logs, t0 = [], [], time.time()
    for f in range(1, 6):
        fp = out / "folds" / f"fold{f}.npz"
        if fp.exists():
            z = np.load(fp)
            va, pv, ep, log = z["va"], z["pv"], int(z["ep"]), [tuple(r) for r in z["log"]]
            how = "저장된 결과 씀"
        else:
            va, pv, ep, log = run_fold(f, pos31, tgt, mask, fold, hold, args, dev)
            save_atomic(fp, lambda fh: np.savez_compressed(fh, va=va, pv=pv, ep=ep, log=np.array(log, float)))
            how = f"{time.time() - t0:.0f}초"
        oof[va] = pv
        eps.append(ep)
        logs += log
        print(f"{name} 조각{f}: 가장 좋던 학습 횟수 {ep}, 검증 창 {len(va)}, {how}", flush=True)
    save_atomic(out / "oof_pred.npz", lambda fh: np.savez_compressed(fh, pred=oof, idx=idx))
    csv = "fold,epoch,train_loss,body3,body8,body15,body30,main\n" + "".join(
        f"{int(r[0])},{int(r[1])}," + ",".join(f"{v:.5f}" for v in r[2:]) + "\n" for r in logs)
    save_atomic(out / "fold_log.csv", lambda fh: fh.write(csv.encode("utf-8-sig")))
    tg, mk = torch.from_numpy(d["target"][idx]), torch.from_numpy(d["mask"][idx])
    pr = torch.from_numpy(oof)
    s = np.stack([mpjpe(pr[fold == f][:, :, :23], tg[fold == f][:, :, :23], mk[fold == f], BODY) for f in range(1, 6)])
    lines = [f"{name}: 창 {len(idx)}개, 영상 {len(np.unique(d['vid'][idx]))}개, 가장 좋던 학습 횟수 {eps}",
             "몸 17점 관절 평균 위치 오차 (3·8·15·30장 뒤) " + "  ".join(f"{m:.3f}±{v:.3f}" for m, v in zip(s.mean(0), s.std(0))),
             "조각별 " + " | ".join(" ".join(f"{v:.3f}" for v in row) for row in s)]
    save_atomic(out / "score.txt", lambda fh: fh.write("\n".join(lines).encode("utf-8")))
    print("\n".join(lines))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
