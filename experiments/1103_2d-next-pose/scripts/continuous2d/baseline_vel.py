"""10단계: 여러 장 평균 속도 기준선 (11/05)

'같은 속도로 계속'(3D 팀과 맞춘 정의)은 마지막 두 장 차이로 속도를 내서, 장마다의 흔들림이 1초 뒤엔 30배가 된다.
여기서는 속도 = (마지막 장 - k장 앞) ÷ k 로 내서 흔들림을 평균으로 줄인다. 1초 뒤 = 마지막 장 + 속도 × 30.
k = 1이 지금 정의. 참고용이고, 3D 팀과 같이 쓰는 정의는 안 바꾼다.

데이터·채점은 prep_train10.py와 같음 (out/train10/front_trainval.npz, 몸 17점 MPJPE, 검증 조각 5개 평균±표준편차)
결과: out/train10/baseline_vel.txt, baseline_err.npz에 없는 k별 오차는 baseline_vel_err.npz
실행: .venv\\Scripts\\python.exe scripts\\continuous2d\\baseline_vel.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prep_train10 import BODY, HAND, mpjpe  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
T10 = ROOT / "out" / "train10"
KS = (1, 2, 3, 5, 10, 15, 30)


def main():
    d = np.load(T10 / "front_trainval.npz")
    pos31, tgt, mask, fold, offs = d["pos31"], d["target"], d["mask"], d["fold"], d["offsets"]
    last = pos31[:, -1]
    copy = np.linalg.norm(last[:, None] - tgt, axis=-1)
    out = ["속도 = (마지막 장 - k장 앞) ÷ k, 예측 = 마지막 장 + 속도 × 장 수. k=1이 3D 팀과 맞춘 '같은 속도로 계속'",
           "몸 17점 MPJPE (몸통 길이 단위), 검증 조각 5개 평균±표준편차, 오른쪽 = 그대로 복사보다 덜 틀린 비율 (조각별 평균)",
           f"{'':18s}" + "".join(f"{k:>3d}장 뒤        " for k in offs)]
    errs = {}
    for name, err in [("그대로 복사", copy)] + [(f"속도 {k}장 평균", None) for k in KS]:
        if err is None:
            k = int(name.split()[1][:-1])
            vel = (last - pos31[:, -1 - k]) / k
            err = np.linalg.norm(np.stack([last + vel * h for h in offs], 1) - tgt, axis=-1)
            errs[k] = err.astype(np.float32)
        for part, joints in [("몸", BODY), ("손", HAND)]:
            s = np.stack([mpjpe(err[fold == f], mask[fold == f], joints) for f in range(1, 6)])
            c = np.stack([mpjpe(copy[fold == f], mask[fold == f], joints) for f in range(1, 6)])
            gain = ((c - s) / c).mean(0)
            out.append(f"{name:12s} {part} " + "  ".join(f"{m:.3f}±{v:.3f}" for m, v in zip(s.mean(0), s.std(0)))
                       + "   " + " ".join(f"{g:+.1%}" for g in gain))
    np.savez_compressed(T10 / "baseline_vel_err.npz", **{f"k{k}": e for k, e in errs.items()})
    (T10 / "baseline_vel.txt").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
