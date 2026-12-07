"""Build notebooks/03_com_trajectory.ipynb (centre-of-mass experiment on a saved bundle)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# 03. 무게중심 궤적 실험

저장된 `skeleton.parquet`, `limbs.parquet`만 사용합니다(영상은 오버레이를 만들 때만 필요). 물리 판정의 1단계입니다.

- **방법:** 분절법. 분절 질량비와 분절 내 무게중심 위치는 de Leva(1996) 표를 씁니다. MediaPipe에 없는 기준점은 대체합니다(머리 무게중심 = 양 귀 중점, 흉골상단 = 양 어깨 중점, 셋째 손허리뼈 = 검지와 새끼 중점).
- **단위:** 길이는 **키 대비 %**입니다. 키 px는 팔다리 분절 길이에서 추정하므로 실제 키를 몰라도 됩니다. 사용자 키(m)를 넣으면 m로도 환산합니다.
- **신뢰도:** 프레임별로, 모든 기준점이 visibility 기준을 넘는 분절의 질량 합입니다. 가려진 관절은 모델이 추정한 값이 그대로 쓰이므로 이 값으로 걸러야 합니다.
- **정지 구간:** 보이는 손발 끝점이 모두 거의 멈춘 구간입니다. 접촉 상태(`contacts`)가 생기기 전까지 쓰는 임시 기준입니다.
- 범위 밖: 접촉 판정, 지지 다각형, 힘 균형."""),
    md("## 1. 경로와 실험 설정"),
    code('''from pathlib import Path
import sys, json

PROJECT_ROOT = Path.cwd().resolve()
if PROJECT_ROOT.name == "notebooks":
    PROJECT_ROOT = PROJECT_ROOT.parent
OUTPUT_DIR = PROJECT_ROOT / "data/processed"
VIDEO_ID = "test_2_2cd421fa"  # None이면 가장 최근 번들
VIDEO_PATH = PROJECT_ROOT / "videos/test_2.mp4"  # 오버레이용. 없으면 MAKE_VIDEO = False
SEX = "male"  # de Leva 표 선택: male / female (온보딩 값)
USER_HEIGHT_M = None  # 온보딩 키(m). None이면 키 대비 %만 출력
MAKE_VIDEO = True
sys.path.insert(0, str(PROJECT_ROOT / "src"))'''),
    md("## 2. 저장된 결과 로드"),
    code('''import numpy as np
import pandas as pd

if VIDEO_ID is None:
    VIDEO_ID = sorted(OUTPUT_DIR.glob("*/meta.json"), key=lambda p: p.stat().st_mtime)[-1].parent.name
bundle_dir = OUTPUT_DIR / VIDEO_ID
meta = json.loads((bundle_dir / "meta.json").read_text(encoding="utf-8"))
skeleton = pd.read_parquet(bundle_dir / "skeleton.parquet")
limbs = pd.read_parquet(bundle_dir / "limbs.parquet")
exp_dir = bundle_dir / "experiments/com"
exp_dir.mkdir(parents=True, exist_ok=True)
print(VIDEO_ID, meta["width"], "x", meta["height"], meta["n_frames"], "frames")'''),
    md("## 3. 키 px 추정 (스케일)\n\n분절마다 따로 추정한 값의 차이가 이 추정의 불확실성입니다. 투영은 길이를 줄이기만 하므로 잘 보인 프레임의 상위 분위수를 씁니다. `world_stature_m_by_segment`는 MediaPipe world 좌표(m)로 같은 계산을 한 값입니다."),
    code('''from climbexp.com import compute_com, estimate_stature_px, find_static_intervals, interval_metrics

scale = estimate_stature_px(skeleton)
S = scale["stature_px"]
print(json.dumps(scale, indent=1))
if USER_HEIGHT_M:
    print(f"px per m ≈ {S / USER_HEIGHT_M:.1f}")

# 높이에 따른 스케일 변화(아래에서 올려 찍은 카메라의 원근 확인)
frames = np.sort(skeleton.frame_idx.unique())
for part in np.array_split(frames, 3):
    est = estimate_stature_px(skeleton[skeleton.frame_idx.isin(part)])
    print(f"frames {part[0]}-{part[-1]}: stature_px {est['stature_px']:.0f}")'''),
    md("## 4. 무게중심, 정지 구간, 그림, 오버레이\n\n계산과 저장은 `climbexp.com_experiment.run_com_experiment` 하나가 맡습니다(일괄 실행 스크립트와 같은 코드). 결과는 `<번들>/experiments/com/`에 저장됩니다. 오버레이 점 색: 초록 신뢰도 ≥ 0.8, 주황 0.5~0.8, 빨강 < 0.5. 흰 삼각형은 양발 중점입니다."),
    code('''from climbexp.com_experiment import run_com_experiment

video = VIDEO_PATH if MAKE_VIDEO and VIDEO_PATH.is_file() else None
summary = run_com_experiment(bundle_dir, sex=SEX, user_height_m=USER_HEIGHT_M, video_path=video)
print(json.dumps({k: v for k, v in summary.items() if k != "scale"}, indent=1, ensure_ascii=False))
pd.read_csv(exp_dir / "still_intervals.csv").round(2)'''),
    md("## 5. 시계열\n\n회색은 정지 구간입니다. 신뢰도 0.8 아래 구간은 손 위치가 모델 추정값입니다. 깊이(world z)는 골반 기준 상대값이며 벽까지 거리가 아닙니다."),
    code('''from IPython.display import Image, display
display(Image(filename=str(exp_dir / "com_timeseries.png")))'''),
    md("""## 6. 해석할 때 주의

- **스케일:** 팔다리 분절별 키 추정의 차이(`spread_ratio`)가 곧 불확실성입니다. 위팔은 MediaPipe 어깨점이 실제 어깨 관절보다 안쪽에 찍혀 짧게 나오는 경향이 있습니다. world 좌표 기반 값은 분절마다 크게 달라 스케일 근거로 쓰기 어렵습니다.
- **원근:** 카메라가 낮은 곳에서 올려 찍으면 높이에 따라 px/m가 변합니다. 3번 셀의 구간별 키 추정과 summary의 `perspective_ratio`로 크기를 확인하세요.
- **가림:** 신뢰도가 낮은 구간(손이 몸 뒤로 숨는 구간)은 손 질량 비중이 작아 무게중심 영향은 작지만, 정지 구간 판정과 손 높이 지표는 크게 틀릴 수 있습니다.
- **정지 구간 기준:** 속도 임계값(키 대비 0.1/s)과 평활 창(15프레임)은 test_2를 보고 정한 초기값입니다. 접촉 상태가 생기면 그것으로 대체합니다.
- **2D:** 벽에 수직인 방향의 무게중심 위치(골반–벽 거리)는 이 실험에서 나오지 않습니다."""),
]

notebook = nbf.v4.new_notebook(cells=cells)
notebook.metadata.kernelspec = {"display_name": "Python 3.11 (climb-exp RTX 4050)", "language": "python", "name": "climb-exp"}
notebook.metadata.language_info = {"name": "python", "version": "3.11"}
nbf.validate(notebook)
nbf.write(notebook, ROOT / "notebooks" / "03_com_trajectory.ipynb")
print("wrote notebooks/03_com_trajectory.ipynb")
