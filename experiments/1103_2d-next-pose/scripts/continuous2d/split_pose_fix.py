"""관절 정답 시트 결과를 원본 좌표로 바꾸고 입력용/검증용 두 파일로 나눠 저장 (11/04)

- 시트 좌표(잘라 낸 사진) → 원본 영상 픽셀: x / scale + x0 (key.csv)
- 보정 (규칙에 맞추기, 원래 값은 원래_상태·원래_확실도 열에 남김)
  1. 뒷모습이라 코가 안 보이는데 짐작으로 둔 코 → '안 보임' (11/04 규칙: 뒷모습이면 코는 무조건 안 보임)
     메모에 코가 안 보인다고 적은 프레임만. 얼굴이 돌아가 코끝이 보이는 프레임은 그대로
  2. 메모에 "안 보이는데 위치는 대충"이라고 적은 점 → '애매' (시트 기준: 대충만 알면 애매)
- 입력용 = 규칙 기준값 맞추기, 검증용 = 채점. 같은 점으로 맞추고 채점하지 않으려고 파일을 나눔

결과: out/pose_fix_v2/관절_정답_결과_원본.csv(받은 그대로), 관절정답_입력용.csv, 관절정답_검증용.csv
사용: python split_pose_fix.py <관절_정답_결과.csv>
"""
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out" / "pose_fix_v2"
NOSE_HIDDEN = [5, 6, 9, 14, 20, 22, 27, 40]  # 메모: 코가 보이진 않음
UNSURE = {21: ["오른귀"], 23: ["오른발목", "오른뒤꿈치"], 37: ["왼귀"]}  # 메모: 안 보이는데 위치는 대충


def main(src):
    shutil.copyfile(src, OUT / "관절_정답_결과_원본.csv")
    r = pd.read_csv(src)
    k = pd.read_csv(OUT / "key.csv").set_index("q")
    assert r.q.nunique() == len(k) and (r.groupby("q").size() == 25).all()
    r["원래_상태"], r["원래_확실도"], r["보정"] = r.상태, r.확실도, ""
    m = r.q.isin(NOSE_HIDDEN) & (r.점번호 == 0) & (r.상태 != "안 보임")
    r.loc[m, ["상태", "보정"]] = ["안 보임", "뒷모습 코 → 안 보임"]
    for q, names in UNSURE.items():
        m = (r.q == q) & r.점이름.isin(names) & (r.상태 != "안 보임") & (r.확실도 == "확실")
        r.loc[m, ["확실도", "보정"]] = ["애매", "메모: 안 보이는데 위치는 대충 → 애매"]
    kk = k.loc[r.q]
    r["용도"], r["영상"], r["프레임"] = kk.용도.values, kk.영상.values, kk.프레임.values
    r["valid"], r["view"] = kk.valid.values, kk.view.values
    for a in ["원래", "고친"]:
        r[f"{a}x"] = (r[f"{a}x"] / kk.scale.values + kk.x0.values).round(1)
        r[f"{a}y"] = (r[f"{a}y"] / kk.scale.values + kk.y0.values).round(1)
    r = r.rename(columns={"원래x": "모델x", "원래y": "모델y", "고친x": "정답x", "고친y": "정답y"})
    cols = ["q", "용도", "영상", "프레임", "valid", "view", "점번호", "점이름", "상태", "확실도", "모델x", "모델y", "정답x", "정답y",
            "원래_상태", "원래_확실도", "보정", "메모"]
    for role, name in [("입력용", "관절정답_입력용.csv"), ("검증용", "관절정답_검증용.csv")]:
        part = r[r.용도 == role][cols]
        part.to_csv(OUT / name, index=False, encoding="utf-8-sig")
        print(role, part.q.nunique(), "프레임", len(part), "점", dict(part.상태.value_counts()), "애매", int((part.확실도 == "애매").sum()), flush=True)
    print("보정", int((r.보정 != "").sum()), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
