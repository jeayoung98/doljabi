"""Build notebooks/04_contacts.ipynb (limb-hold contact states on a saved bundle)."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# 04. 접촉 상태 시퀀스

저장된 `skeleton.parquet`과 홀드 외곽선(`holds.json`의 `polygon_px`)으로 손발마다 프레임별 접촉 홀드를 정합니다. 규칙 기준선입니다.

- **라벨:** 홀드 ID / `none`(보이는데 홀드 위가 아님) / `unknown`(그 손발의 점이 모두 visibility 기준 미만이라 판단 보류).
- **판정:** 보이는 손발 점(손은 손목, 검지, 새끼 / 발은 뒤꿈치, 발끝) 중 외곽선에 가장 가까운 점의 거리를 키 px로 나눈 값이 `enter` 이하이고 손발이 거의 멈춰 있으면 그 홀드에 들어갑니다. 한 번 들어가면 `stay` 이하인 동안 유지합니다(이웃 홀드로 깜빡이는 것 방지). `min_duration_ms`보다 짧은 접촉은 버리고, 같은 홀드 근처를 벗어나지 않은 짧은 들썩임은 다시 잡은 것으로 봅니다.
- **가려진 구간:** 앞뒤가 같은 홀드인 `unknown` 구간은 `inferred_hold`에 그 홀드를 따로 적습니다. 관측과 추정을 섞지 않기 위해서입니다.
- **결과:** `<번들>/experiments/contacts/`에 `contacts.parquet`, `states.csv`(네 손발 조합이 같은 구간), `moves.csv`(손발별 홀드 이동), 타임라인 그림, 수동 라벨 양식.
- **한계:** 2D 근접일 뿐 힘을 받는지는 모릅니다. 외곽선이 없는 번들은 박스로 대신 계산하고 summary에 경고가 남습니다(`--force`로 재추출 필요)."""),
    md("## 1. 설정"),
    code('''from pathlib import Path
import sys, json

PROJECT_ROOT = Path.cwd().resolve()
if PROJECT_ROOT.name == "notebooks":
    PROJECT_ROOT = PROJECT_ROOT.parent
OUTPUT_DIR = PROJECT_ROOT / "data/processed"
VIDEO_ID = "test_2_2cd421fa"
HOLDS_FILE = "holds.json"  # SAM 외곽선이 들어간 holds.json (재추출 후)
VIDEO_PATH = PROJECT_ROOT / "videos/test_2.mp4"  # 오버레이용
MAKE_VIDEO = True
PARAMS = {}  # 예: {"visibility": 0.3, "enter": 0.02, "stay": 0.035, "speed": 0.15}
sys.path.insert(0, str(PROJECT_ROOT / "src"))'''),
    md("## 2. 실행"),
    code('''import pandas as pd
from climbexp.contact_experiment import run_contact_experiment

bundle_dir = OUTPUT_DIR / VIDEO_ID
exp_dir = bundle_dir / "experiments/contacts"
video = VIDEO_PATH if MAKE_VIDEO and VIDEO_PATH.is_file() else None
summary = run_contact_experiment(bundle_dir, params=PARAMS, video_path=video, holds_file=HOLDS_FILE)
print(json.dumps({k: v for k, v in summary.items() if k != "params"}, indent=1, ensure_ascii=False))'''),
    md("## 3. 타임라인\n\n칠한 막대 = 홀드 위, 빗금 = 가려짐(앞뒤가 같은 홀드면 그 색으로 옅게), 빈칸 = none."),
    code('''from IPython.display import Image, display
display(Image(filename=str(exp_dir / "contact_timeline.png")))'''),
    md("## 4. 무브 목록\n\n`same_hold`는 같은 홀드를 다시 잡은 것, `flight_ms`가 매우 짧은(150ms 미만) 이동은 이웃 홀드 사이를 미끄러지거나 판정이 흔들린 경우일 수 있어 영상으로 확인이 필요합니다."),
    code('''moves = pd.read_csv(exp_dir / "moves.csv")
moves[~moves.same_hold].round(0)'''),
    md("""## 5. 수동 라벨과 비교

`labels_template.csv`에는 2초 간격과 자동 라벨이 바뀌는 프레임이 들어 있습니다. 오버레이 영상(`contact_overlay.mp4`)이나 원본을 보며 손발 칸에 홀드 ID(`hold_map.png`의 번호), `none`, `unknown` 중 하나를 적고 `labels_filled.csv`로 저장한 뒤 아래 셀을 실행하세요. 비워 둔 칸은 평가에서 빠집니다. 자동 라벨이 바뀌는 프레임을 많이 담고 있어서, 이 비교는 경계에서의 정확도를 엄하게 보는 쪽으로 기울어 있습니다."""),
    code('''from climbexp.contacts import evaluate

filled = exp_dir / "labels_filled.csv"
if filled.is_file():
    contacts = pd.read_parquet(exp_dir / "contacts.parquet")
    display(evaluate(contacts, pd.read_csv(filled, encoding="utf-8-sig")).round(3))
else:
    print("labels_filled.csv 없음")'''),
]

notebook = nbf.v4.new_notebook(cells=cells)
notebook.metadata.kernelspec = {"display_name": "Python 3.11 (climb-exp RTX 4050)", "language": "python", "name": "climb-exp"}
notebook.metadata.language_info = {"name": "python", "version": "3.11"}
nbf.validate(notebook)
nbf.write(notebook, ROOT / "notebooks" / "04_contacts.ipynb")
print("wrote notebooks/04_contacts.ipynb")
