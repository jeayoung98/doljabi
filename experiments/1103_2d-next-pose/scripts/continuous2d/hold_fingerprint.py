"""13단계 점검 B: 홀드 숫자가 '어느 영상인지' 알려주는 지문 역할을 하나 (11/11)

창 3,000개를 무작위로 골라, 같은 조각 안 앞뒤 2초(60장) 창은 빼고 나머지 65,769창 중 가장 비슷한 창을 찾음.
그 창이 같은 영상이면 '지문으로 알아봄'. 홀드 숫자로 찾을 때 vs 뼈대 숫자로 찾을 때 비교.
- 홀드 숫자만으로 같은 영상을 거의 다 찾으면: 모델이 홀드를 '이 영상 이 장면' 표시로 쓸 수 있음 (외울 수 있는 길)
- 우연 = 후보 창 중 같은 영상 창 비율
- 숫자마다 학습 창 평균·표준편차로 표준화한 뒤 거리 (모델 입력과 같은 방식)

결과: out/train13/fingerprint.txt
실행: C:\\ssafy\\ai\\.venv\\Scripts\\python.exe scripts\\continuous2d\\hold_fingerprint.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_hold import select  # noqa: E402
from train_mlp import features  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
HM = ROOT / "out" / "hold_maps"
N_Q, GAP = 3000, 60


def zs(a):
    a = a.float()
    sd = a.std(0)
    return (a - a.mean(0)) / torch.where(sd < 1e-3, torch.ones_like(sd), sd)


def nn_same(X, vid, run, e, q):
    """q 창마다 (같은 조각 ±GAP 장 빼고) 가장 가까운 창이 같은 영상인가"""
    sq = (X * X).sum(1)
    out = []
    for b in range(0, len(q), 250):
        qq = q[b:b + 250]
        dist = sq[qq][:, None] + sq[None] - 2 * X[qq] @ X.T
        near = (run[qq][:, None] == run[None]) & ((e[qq][:, None] - e[None]).abs() <= GAP)
        dist[near] = float("inf")
        j = dist.argmin(1)
        out.append(vid[j] == vid[qq])
    return torch.cat(out).float()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = np.load(ROOT / "out" / "train10" / "front_trainval.npz")
    idx = select(d, np.load(HM / "hold_feat.npz"), "full")
    vid = torch.from_numpy(d["vid"][idx]).to(dev)
    run = torch.from_numpy(d["run"][idx]).to(dev)
    e = torch.from_numpy(d["e"][idx].astype(np.int64)).to(dev)
    q = torch.from_numpy(np.random.default_rng(0).choice(len(idx), N_Q, replace=False)).to(dev)
    sets = {"뼈대 숫자 (모델 입력 2,760개)": features(torch.from_numpy(d["pos31"][idx]).to(dev))}
    for nm, fn in [("홀드 숫자, 12차시 방식 (448개)", "hold_feat.npz"), ("홀드 숫자, 넓힌 후보 (864개)", "hold_feat_wide.npz"),
                   ("홀드 숫자, 가짜 맵 (864개)", "hold_feat_wide_fake.npz")]:
        if (HM / fn).exists():
            sets[nm] = torch.from_numpy(np.load(HM / fn)["feat"][idx]).to(dev).flatten(1)
    cnt = torch.bincount(vid)
    same_runwin = torch.zeros(N_Q, device=dev)
    for k, qq in enumerate(q):
        same_runwin[k] = ((run == run[qq]) & ((e - e[qq]).abs() <= GAP)).sum()
    chance = ((cnt[vid[q]] - same_runwin) / (len(idx) - same_runwin)).mean().item()
    lines = [f"창 {len(idx)}개 중 {N_Q}개를 골라, 같은 조각 앞뒤 {GAP}장(2초) 창을 빼고 가장 비슷한 창을 찾음",
             f"우연히 같은 영상일 확률: {chance:.1%}", ""]
    for nm, X in sets.items():
        r = nn_same(zs(X), vid, run, e, q)
        lines.append(f"{nm}: 가장 비슷한 창이 같은 영상 {r.mean().item():.1%}")
        del X
    txt = "\n".join(lines)
    (ROOT / "out" / "train13" / "fingerprint.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
