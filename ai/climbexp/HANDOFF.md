# climb-exp 코드 전달 안내

> **최종 결과(다음 동작 추천, 루트 추천)를 다시 계산하려면 `REPRODUCE.md`를 보세요.** 자료 위치, 지표 정의, 결과별 명령이 정리돼 있습니다. 아래는 초기 추출 파이프라인 안내입니다.

원본 영상과 산출물을 뺀 **코드 전용 패키지**입니다. 프로젝트 전체 사용법은 `README.md`, 검증 기록은 `VALIDATION.md`를 보세요. 이 문서는 무엇이 들어 있고 무엇이 빠졌는지, 받은 뒤 어떻게 돌리는지만 정리합니다.

## 들어 있는 것

| 경로 | 내용 |
|---|---|
| `src/climbexp/` | 본체 패키지. 추출 파이프라인(`pipeline.py`), 포즈(`pose.py`), 홀드 검출·SAM(`holds.py`), 카메라 정합(`camera.py`), 무게중심(`com*.py`), 접촉(`contact*.py`), stance(`stances.py`, `statics.py`), 합성 데이터(`synth.py`), 스키마·로더(`schema.py`, `io_data.py`) |
| `scripts/` | 실행 진입점. 단일 추출 `extract.py`, 폴더 일괄 `batch_extract.py`, 모델 다운로드 `download_*.py`, 합성 데이터 `gen_synth.py`/`train_synth.py`/`eval_real.py`, 코퍼스 `stance_corpus.py`, 라벨링 `gate_label_kit.py`, VLM 비교 준비 `vlm_probe.py` |
| `configs/default.yaml` | 기본 설정. 경로는 모두 프로젝트 상대 경로라 폴더 위치와 무관하게 동작 |
| `notebooks/` | 추출(01), QA(02), 무게중심(03), 접촉(04), 실험 템플릿 |
| `tests/` | pytest. 합성 영상으로 돌아가므로 원본 영상 없이 실행 가능 |
| `data/raw/` | 스모크 테스트용 합성 영상(42KB)과 수동 홀드 주석 예시 |
| `data/synth/` | 합성 실험의 **결과·라벨·로그만** (results.json, gate_labels.csv, real_candidates.csv, vlm_probe CSV, 버전별 코드 스냅샷) |
| `data/processed/_batch/report_20261023_141043.csv` | 최근 일괄 추출 리포트 1개 (영상별 상태·홀드 수·카메라 판정 요약) |
| `data/processed/_corpus/` | 전체 번들에서 뽑은 stance/move 코퍼스 CSV (812KB). 번들 없이도 분석·`gate_label_kit.py` 입력으로 사용 가능 |
| `requirements*.txt`, `pyproject.toml` | 의존성 고정 버전 |

## 빠진 것과 다시 얻는 법

| 빠진 것 | 원래 크기 | 다시 얻는 법 |
|---|---|---|
| `videos/` 원본 영상 | 약 41GB | 별도 전달(드라이브 등). 받은 뒤 `videos/`에 넣기 |
| `data/processed/<video_id>/` 추출 번들 178개 | 약 5.6GB (QA 영상 4.5GB 포함) | 영상을 받아 `python scripts/batch_extract.py`로 재생성 |
| `models/*.pt`, `*.task` 가중치 | 약 75MB | 아래 "설치" 단계의 다운로드 스크립트로 받음 |
| `data/synth/**/part_*.parquet` 합성 데이터 | 약 40MB | `python scripts/gen_synth.py --scenarios 2000 --workers 12 --out data/synth/v1_3` 처럼 재생성 (시드 고정) |
| `data/synth/gate_labels*/frames/*.jpg`, `v2_gate/*.jpg` | 약 30MB | `scripts/gate_label_kit.py`로 재생성. 라벨 결과 `gate_labels.csv`는 포함됨 |
| `.venv`, `.python`, `.uv-cache`, `.test-tmp`, `.runtime`, `__pycache__` | - | 로컬 환경 파일. 아래 설치로 새로 만듦 |

> 노트북 02~04와 `stance_corpus.py`(코퍼스 재생성)는 **추출 번들(`data/processed/`)이 있어야** 동작합니다. 코드만 받은 상태에서는 테스트와 합성 실험까지만 바로 돌아갑니다.

## 설치 (Windows, Python 3.11)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# GPU(CUDA 12.8) 사용 시. 없으면 configs/default.yaml의 holds.device, segmenter.device를 'cpu'로, holds.half를 false로
python -m pip install -r requirements-gpu.txt

# 모델 가중치
python scripts/download_models.py        # MediaPipe pose heavy
python scripts/download_hold_model.py    # YOLOv8 FreeClimbs 홀드 검출 (AGPL-3.0)
python scripts/download_sam_model.py     # MobileSAM 홀드 외곽선
```

## 동작 확인

```powershell
python -m pytest -q                       # 단위 테스트 (모델 없으면 통합 테스트만 skip)
python scripts/extract.py --video data/raw/videos/synthetic_rotated.mp4 --manual data/raw/holds_manual/synthetic_rotated.json
```

두 번째 명령이 `data/processed/synthetic_rotated_*/`를 만들면 파이프라인 전체가 정상입니다(사람 없는 합성 영상이라 포즈 미검출은 정상).

## 실제 영상 처리

```powershell
python scripts/batch_extract.py --dry-run                 # videos/ 대상 목록 확인
python scripts/batch_extract.py --com --contacts          # 추출 + 무게중심 + 접촉
python scripts/stance_corpus.py                           # 번들 전체 stance/move 코퍼스
```

RTX 4050 기준 설정입니다. VRAM이 부족하면 `holds.image_size`를 1280으로 낮추세요.
