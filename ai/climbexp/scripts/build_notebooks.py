"""Rebuild portable thin notebooks; extraction and QA logic remains in src/."""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SETUP = '''from pathlib import Path
import sys

# Path settings: edit this one cell when using your own video/bundle.
PROJECT_ROOT = Path.cwd().resolve()
if PROJECT_ROOT.name == "notebooks":
    PROJECT_ROOT = PROJECT_ROOT.parent
CONFIG_PATH = PROJECT_ROOT / "configs/default.yaml"
VIDEO_PATH = PROJECT_ROOT / "data/raw/videos/synthetic_rotated.mp4"
MANUAL_PATH = PROJECT_ROOT / "data/raw/holds_manual/synthetic_rotated.json"
OUTPUT_DIR = PROJECT_ROOT / "data/processed"
VIDEO_ID = None  # Set to the exact processed directory name; otherwise choose the latest bundle.
FORCE = False
sys.path.insert(0, str(PROJECT_ROOT / "src"))
'''
LOAD = '''from climbexp.io_data import load_video_bundle

if VIDEO_ID is None:
    candidates = sorted(OUTPUT_DIR.glob("*/meta.json"), key=lambda path: path.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError("No saved bundle. Run 01 or scripts/extract.py first.")
    VIDEO_ID = candidates[-1].parent.name
bundle = load_video_bundle(VIDEO_ID, OUTPUT_DIR)
bundle_dir = OUTPUT_DIR / VIDEO_ID
print(f"Loaded saved bundle: {VIDEO_ID}")
'''


def write(name: str, cells: list) -> None:
    """Validate nbformat before writing a Python 3 notebook."""
    notebook = nbf.v4.new_notebook(cells=cells)
    notebook.metadata.kernelspec = {"display_name": "Python 3.11 (climb-exp RTX 4050)", "language": "python", "name": "climb-exp"}
    notebook.metadata.language_info = {"name": "python", "version": "3.11"}
    nbf.validate(notebook)
    nbf.write(notebook, ROOT / "notebooks" / name)


if __name__ == "__main__":
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    write("01_extract_holds_skeleton.ipynb", [
        md("# 01 · 홀드와 스켈레톤 추출\n영상 → 검증된 표준 중간 데이터. 기본 예제는 **사람이 없는 합성 VFR 영상**이며 실제 클라이밍 정확도를 평가하지 않습니다. 먼저 README의 샘플 생성과 모델 다운로드를 실행하세요."),
        md("## 1. 경로 및 재실행 설정"), code(SETUP),
        md("## 2. 설정 로드와 추출\n이미 완료된 영상은 기본적으로 건너뜁니다. 설정 변경을 반영하려면 `FORCE=True`로 실행하세요. 수동 주석 경로를 `None`으로 설정하면 YAML의 홀드 설정을 사용합니다."),
        code('''from climbexp.config import load_config
from climbexp.pipeline import extract_video

config = load_config(CONFIG_PATH)
config["paths"]["output_dir"] = str(OUTPUT_DIR)
if MANUAL_PATH is not None:
    config["holds"]["manual_path"] = str(MANUAL_PATH)
output = extract_video(VIDEO_PATH, config, force=FORCE)
VIDEO_ID = output.name
print(output)
'''),
        md("## 3. 저장된 결과 재검증"), code(LOAD),
        code('''from climbexp.viz import summarize
summarize(bundle, bundle["meta"]["config"]["qa"])
'''),
        md("## 다음 단계\n02 노트북에서 QA 결과를 확인하세요. 검출 실패도 데이터에 남으며, 저장된 `timestamp_ms`는 디코더의 실제 시각입니다."),
    ])
    write("02_qa_extraction.ipynb", [
        md("# 02 · 추출 QA\n저장된 데이터와 QA 파일만 읽습니다. 원본 영상과 모델 없이 실행할 수 있습니다. 합성 예제에서 포즈 검출 실패율 100%는 예상 동작이며 정확도 점수가 아닙니다."),
        md("## 1. 경로 설정"), code(SETUP), md("## 2. 결과 로드"), code(LOAD),
        md("## 3. 요약 통계"), code('''from climbexp.viz import summarize, overlay_samples, plot_limb_timeseries
summary = summarize(bundle, bundle["meta"]["config"]["qa"])
summary
'''),
        md("## 4. 저장된 오버레이 샘플"), code('''import matplotlib.pyplot as plt
overlay_samples(bundle_dir / "qa/overlay.mp4", bundle["meta"]["config"]["qa"]["preview_frames"])
plt.show()
'''),
        md("## 5. 사지 끝점과 visibility 시간축\n빈 선은 검출 실패/누락을 뜻합니다. 이동량에는 실제 동작도 포함되므로 지터와 동일시하지 마세요."),
        code('''plot_limb_timeseries(bundle)
plt.show()
'''),
    ])
    write("_template_experiment.ipynb", [
        md("# 후속 실험 시작점\n저장된 홀드 지도와 사지 궤적을 읽기만 합니다. 접촉 판정, stance, 물리 모델은 이 노트북의 범위 밖입니다."),
        md("## 1. 경로 설정"), code(SETUP), md("## 2. 검증된 중간 데이터 로드"), code(LOAD),
        code('''meta = bundle["meta"]
holds = bundle["holds"]
skeleton = bundle["skeleton"]
limbs = bundle["limbs"]
print(f"{meta['n_processed_frames']} frames, {len(holds)} holds")
'''),
        md("## 3. 왼손 궤적\n좌표 원점은 회전 보정 영상의 좌상단, x는 오른쪽, y는 아래쪽, 단위는 px입니다. World landmarks는 골반 중심 상대 좌표(m)이며 벽 좌표가 아닙니다. 합성 예제는 사람이 없어 궤적이 표시되지 않습니다."),
        code('''import matplotlib.pyplot as plt
from climbexp.viz import plot_trajectory
plot_trajectory(bundle, bundle_dir / "qa/hold_map.png", limb="LH")
plt.show()
'''),
    ])
