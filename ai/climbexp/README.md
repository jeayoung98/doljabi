# climb-exp · 클라이밍 영상 중간 데이터 추출

> Jira: S15P31A203-355 (이관). 담당: 김효정.
> 이 폴더는 GPU 서버 `~/dolj/climb-exp-nm` 에서 돌리는 실험 코드의 스냅샷이다. 영상·추출 번들(`data/`)·모델 가중치(`models/`)·실행 결과(`runs/`, `logs/`)는 커밋하지 않는다. 영상 원본은 Drive, 가중치는 `scripts/download_*.py` 로 받는다.
> 아래 본문의 명령은 이 폴더(`ai/climbexp`)를 프로젝트 루트로 보고 실행한다. 서버 큐 스크립트(`*.sh`)는 `~/climb-exp/.venv` 파이썬을 쓴다.

영상에서 홀드와 MediaPipe 포즈를 추출해 **검증된 표준 파일**로 저장하는 Python 3.11 실험 프로젝트입니다. 접촉 판정, stance, 픽셀→미터 변환, 학습은 포함하지 않습니다.

## 설치

프로젝트 폴더에서 실행합니다. CPU가 기본이며 별도 FFmpeg 프로그램 없이 PyAV의 디코더/인코더를 사용합니다.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

`uv` 사용 시 `uv venv --python 3.11` 후 `uv pip install -r requirements.txt`도 가능합니다. 현재 작업 폴더에는 `.venv`와 기본 heavy 모델을 준비해 두었습니다. 주요 의존성은 `requirements.txt`에 버전을 고정했습니다. MediaPipe와 Ultralytics가 각각 요구하는 OpenCV 두 배포판은 같은 버전으로 맞췄습니다.

이 프로젝트의 기본 실행 설정은 RTX 4050에 맞춰져 있습니다. YOLO 홀드 검출은 CUDA GPU 0과 FP16을 사용합니다. Windows용 MediaPipe Tasks는 GPU delegate를 지원하지 않으므로 자세 추출은 CPU에서 실행됩니다.

```powershell
# uv로 만든 현재 가상환경에 CUDA PyTorch 설치
$env:UV_CACHE_DIR="$PWD\.uv-cache"
uv pip install --python .venv\Scripts\python.exe -r requirements-gpu.txt

# 확인 결과에 True와 RTX 4050이 표시되어야 함
.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

## 모델 다운로드

```powershell
python scripts/download_models.py
python scripts/download_models.py --variant full
python scripts/download_models.py --variant lite
python scripts/download_hold_model.py
```

기본 자세 모델은 `pose_landmarker_heavy.task`입니다. full/lite를 사용하려면 YAML의 `pose.variant`도 변경하세요. 사용자 지정 `pose.model_path`는 기본 다운로드 명령에도 반영됩니다. 기본 홀드 모델은 FreeClimbs 데이터로 미세조정된 `yolov8n-freeclimbs-detect-2.pt`이며 `scripts/download_hold_model.py`가 Hugging Face에서 받습니다. 이 모델은 AGPL-3.0 라이선스이고 2560 입력을 권장합니다. 일반 COCO 모델을 홀드 모델로 간주하지 않습니다.

## 홀드 외곽선 (SAM)

YOLO 홀드 모델은 박스만 내므로, 박스 안에만 들어가도 접촉으로 오판할 수 있습니다. 그래서 병합된 홀드 박스를 프롬프트로 SAM을 돌려 `polygon_px`를 홀드 모양 외곽선으로 채웁니다.

```powershell
python scripts/download_sam_model.py                     # 기본 MobileSAM (models/mobile_sam.pt)
python scripts/download_sam_model.py --name sam2.1_b.pt  # SAM2.1 base, yaml의 segmenter.weights도 변경
```

- 설정: `holds.segmenter` (`enabled`, `weights`, `device`, `chunk_size`, `max_occlusion`, `min_area_fraction`, `epsilon_px`).
- 홀드 샘플 프레임 중 사람 박스가 홀드를 가리지 않는 프레임을 골라 마스크를 땁니다. 프레임 수를 줄이도록 탐욕적으로 선택합니다. **포즈 미검출 프레임은 "벽이 비었다"가 아니라 "등반자를 놓쳤다"로 보고 후보에서 뺍니다.** 모든 후보에서 가려진 홀드는 가장 덜 가린 프레임에서 땁니다.
- 마스크는 검출 박스로 잘라서 볼륨이나 옆 홀드로 번진 부분을 버리고, 가장 큰 외곽선만 남깁니다. 마스크 면적이 박스의 `min_area_fraction` 미만이면 실패로 보고 박스를 유지합니다.
- 홀드마다 `mask_source`(`sam` 또는 null), `mask_frame_idx`, `mask_area_fraction`이 추가되고, meta에 `hold_masks` 통계가 남습니다. QA 오버레이는 외곽선이 있으면 박스 대신 외곽선을 그립니다.
- 선택된 프레임을 얻기 위해 영상을 한 번 더 디코딩합니다. 수동 주석 입력에는 적용하지 않습니다.
- 기존 출력에 적용하려면 `--force`로 재추출하세요.

## 바로 실행하는 합성 예제

```powershell
python scripts/create_sample.py --rotated
python scripts/extract.py --video data/raw/videos/synthetic_rotated.mp4 --manual data/raw/holds_manual/synthetic_rotated.json
```

이 예제는 사람 없는 8프레임 VFR 영상에 실제 MP4 회전 메타데이터를 넣은 스모크 입력입니다. 실제 heavy 모델을 실행하지만 포즈 미검출이 예상됩니다. 포즈 정확도나 클라이밍 성능을 평가하는 예제가 아닙니다.

## 실제 영상

`configs/default.yaml`에서 경로와 모델, 임계값을 설정한 후 실행합니다.

```powershell
python scripts/extract.py --video "videos/test_1.mp4" --config configs/default.yaml
python scripts/extract.py --video data/raw/videos/climb.mp4 --manual data/raw/holds_manual/climb.json
python scripts/extract.py --video data/raw/videos/climb.mp4 --weights models/holds.pt
python scripts/extract.py --video data/raw/videos/climb.mp4 --force
```

- YAML 경로는 YAML의 `paths.project_root` 기준입니다. 기본 root는 YAML의 상위 폴더입니다. CLI 경로는 현재 작업 폴더 기준입니다.
- 별도 `--weights` 없이 기본 추천 모델과 RTX 4050을 사용합니다. `holds.device: '0'`, `holds.half: true`, `holds.image_size: 2560`이 기본입니다. VRAM 부족 시 `image_size`를 1280으로 낮추세요.
- 수동 주석이 있으면 YOLO 경로/모델이 잘못되어 있어도 수동 입력을 우선 사용합니다. 둘 다 없으면 추출 전에 명확한 오류를 냅니다.
- `video_id`는 파일명과 파일 전체 SHA-256의 앞 8자리입니다. 기존 정상 출력은 검증 후 건너뜁니다. **설정을 바꾼 재추출에는 `--force`가 필요합니다.** 기본 건너뛰기는 이전 config를 그대로 유지합니다.
- 새 파일을 임시 디렉토리에서 완성한 후 교체하므로 추출/QA 실패 시 기존 출력은 보존됩니다. 같은 video_id에 대한 동시 쓰기는 지원하지 않습니다.
- `stride`는 저장할 포즈 프레임 간격입니다. 홀드 샘플 시각에도 사람 영역을 얻기 위한 추가 포즈 추론을 합니다. 원본 인덱스를 다시 번호 매기지 않습니다.
- 디코더 PTS를 ms로 저장합니다. 누락/역행 PTS는 오류이며 `idx/fps`로 대체하지 않습니다. MediaPipe에는 시작 시각을 뺀 정수 ms를 전달하고, 반올림 충돌만 +1 ms로 조정합니다. 원본 시각은 변경하지 않으며 조정 횟수는 meta에 남습니다.
- **카메라 정합**: 처리하는 모든 프레임을 0번 프레임(기준)에 ORB/RANSAC 호모그래피로 직접 맞춥니다(연쇄하지 않아 오차가 쌓이지 않음). 특징점은 긴 변 `camera.register_max_side`(1280) px 사본에서 찾고 사람 bbox는 가립니다. 프레임별 이동량(네 모서리·중심의 최대 이동)의 `shift_quantile`(0.9) 분위수로 `camera_motion`을 정합니다.
  - `static`: 분위수 ≤ `max_shift_px`(5). 좌표를 건드리지 않습니다(정합 전 결과와 동일).
  - `registered`: 분위수 ≤ 긴 변 × `max_register_shift_fraction`(5%). 스켈레톤 `x_px/y_px`, 홀드 검출·SAM 외곽선을 0번 프레임 px로 옮긴 뒤 병합합니다. 매칭 실패 프레임은 가장 가까운 이전 호모그래피를 씁니다.
  - `excluded`: 그보다 큰 팬·줌. 프레임 0 하나로는 따라갈 수 없어 좌표를 옮기지 않고, 홀드·접촉 분석에서 빼라는 경고를 남깁니다.
  - `unknown`: 매칭 가능한 프레임이 `min_valid_fraction` 미만. 좌표를 옮기지 않습니다. `camera_static`은 static=true, unknown=null, 나머지 false로 호환용으로 남깁니다.
- 홀드 샘플은 실제 시간축에서 균등하게 선택합니다. `support`는 고유 검출 프레임 수 / 전체 샘플 프레임 수입니다. 가림/미검출 프레임도 분모에 포함됩니다. 한 클러스터에는 프레임당 한 표만 반영합니다.
- 빈 벽 사진과 수동 홀드 주석은 회전 보정 영상의 **0번 프레임과 같은 크기·구도**여야 합니다(기준 프레임 좌표). 빈 벽 사진 자체는 정합하지 않습니다. 이 경우 샘플 분모는 1입니다.

## 폴더 일괄 실행

```powershell
python scripts/batch_extract.py --dry-run                      # videos/ 안의 대상 목록만 확인
python scripts/batch_extract.py                                # videos/ 전체 추출 (이미 있는 번들은 건너뜀)
python scripts/batch_extract.py --videos D:\climbs --recursive --force
python scripts/batch_extract.py --com --climbers climbers.csv  # 추출 후 무게중심 실험까지
python scripts/batch_extract.py --contacts                     # 추출 후 접촉 상태 시퀀스까지
python scripts/batch_extract.py --reuse-pose --com --contacts  # 저장된 포즈로 정합·홀드·QA만 다시 (MediaPipe 재실행 없음)
```

- 대상 확장자: mp4, mov, m4v, avi, mkv. 숨김 파일은 제외하고 이름순으로 처리합니다.
- 영상 하나가 실패해도 나머지는 계속 진행합니다. 결과는 `data/processed/_batch/report_<시각>.csv`(영상별 상태, 소요 시간, 실패 프레임 비율, 홀드 수, SAM 외곽선 수, 카메라 고정 여부, 무게중심 요약), 실패한 영상의 traceback은 `errors_<시각>.log`에 남습니다. 리포트는 영상 하나가 끝날 때마다 다시 써서 중간에 멈춰도 끝난 행은 남습니다.
- 홀드 YOLO와 SAM은 배치 전체에서 한 번만 불러옵니다. 포즈 추적기는 추적 상태가 있어서 영상마다 새로 만듭니다.
- **기존 번들은 `--force` 없이는 다시 만들지 않습니다.** SAM 단계를 넣기 전에 만든 번들은 리포트의 `n_sam_masks`가 비어 있으니 `--force`로 재추출하세요.
- `--reuse-pose`: 번들에 저장된 랜드마크(모델 원본 `x_norm/y_norm`)를 그때의 pose/stride 설정으로 재생해 카메라 정합, 홀드 검출·SAM, QA만 다시 만듭니다. 항상 덮어쓰며, 스키마 1.0 번들(정합 이전)도 이 방법으로 1.1로 올립니다. 1.0 번들은 그 전까지 로드 시 버전 오류가 납니다. 사람 마스크는 저장된 등반자 랜드마크 bbox만 씁니다.
- `--com`: 각 번들에 `experiments/com/`을 만듭니다(노트북 03과 같은 함수 `climbexp.com_experiment.run_com_experiment`). `--com-video`를 붙이면 오버레이 영상도 만듭니다(영상 길이만큼 다시 디코딩해서 느림).
- `--climbers`: 영상마다 신체 정보가 다를 때 쓰는 CSV입니다. `video` 칸은 파일명 또는 확장자를 뺀 이름입니다. 없는 영상은 `--sex` 기본값과 키 없음(키 대비 %만 출력)으로 처리합니다.

```csv
video,sex,height_m
test_1.mp4,male,1.74
test_2,female,1.62
```

## 수동 주석

`holds.json`과 동일한 리스트 또는 LabelMe `polygon` JSON을 지원합니다. **회전 보정 후 원본 해상도**에 그려야 합니다. LabelMe의 `imageWidth`/`imageHeight`가 일치해야 하며, 좌표를 조용히 리사이즈하지 않습니다. 수동 native 입력의 라벨 필드는 유지하고 `source`와 `hold_id`만 정규화합니다.

```json
[
  {
    "hold_id": "H1",
    "bbox_px": [100, 200, 140, 230],
    "center_px": [120, 215],
    "polygon_px": null,
    "confidence": 1.0,
    "support": 1.0,
    "source": "manual",
    "type": "unknown",
    "pull_dir": "unknown",
    "is_route": null,
    "start": null,
    "finish": null
  }
]
```

수동 `support=1`은 주석자가 설정한 값이며 영상 검출 빈도가 아닙니다. 자동 홀드의 polygon은 클러스터에서 confidence가 가장 높은 실제 contour를 유지합니다. bbox는 평균 box를 기본으로 그 contour를 포함하도록 확장합니다. ID는 중심 y 내림차순(아래→위), 같은 y에서는 x 오름차순으로 정합니다.

## 출력 스키마 v1.0.0

출력: `data/processed/<video_id>/`. 저장 직전/로드 직후 스키마 검증을 수행하며 손상 데이터를 자동 보정하지 않습니다.

| 파일 | 내용 |
|---|---|
| `meta.json` | 원본 경로, 회전 후 width/height, clockwise rotation, 명목 FPS, 디코딩 n_frames, duration_ms, 좌표계, camera 상태, 모델, config 스냅샷, 패키지 버전, UTC 생성 시각 |
| `holds.json` | hold_id, bbox/center/polygon_px, confidence, support, source, 후속 수동 라벨 필드 |
| `skeleton.parquet` | frame_idx, timestamp_ms, landmark_id, landmark_name, x_px, y_px, x_norm, y_norm, z, visibility, presence, wx, wy, wz, detected |
| `limbs.parquet` | frame_idx, timestamp_ms, limb, x_px, y_px, wx, wy, wz, visibility |
| `camera.parquet` | 처리한 프레임마다 frame_idx, shift_px(측정 이동량, 추정 불가는 null), n_inliers, h0..h8(이 프레임 px → 0번 프레임 px로 **적용한** 호모그래피, 행 우선 3×3; registered가 아니면 단위행렬) |
| `qa/overlay.mp4` | 회전 보정 원본 크기, 홀드 ID·스켈레톤·사지 끝점. 기준 좌표의 표시를 각 프레임의 역호모그래피로 원본 프레임에 되돌려 그림. 전체 원본 프레임과 VFR 표시 간격 유지, 오디오 미포함 |
| `qa/hold_map.png` | 첫 프레임 기준 홀드 ID/support 지도 |
| `qa/summary.json` | 실패 프레임 비율, 랜드마크 평균 visibility, 사지 프레임 간 이동량 분포, 홀드 수, 카메라 이동 |

추가 meta: `camera_motion`, `camera_shift_quantile_px`, `schema_version`, `timestamp_origin_ms`, `n_processed_frames`, `warnings`, `pose_timestamp_adjustments`, `track_reacquisitions`, `hold_sample_frames`, `empty_wall_image`.

좌표는 좌상단 원점, x 오른쪽/y 아래, 단위 px입니다. `x_px/y_px`, 사지 끝점, 홀드는 **0번 프레임(기준) px**입니다. 카메라가 고정이면 원본 프레임 px와 같습니다. x/y normalized 값은 각 프레임 자기 이미지 기준의 모델 원본이므로 화면 밖 좌표도 보존하며, `x_px = 적용 호모그래피(x_norm × width)`가 저장·로드 시 검증됩니다. `z`는 MediaPipe image landmark의 상대 깊이이며 미터로 취급하지 않습니다. `wx,wy,wz`만 미터 단위의 골반 중심 상대 좌표입니다.

매 저장 프레임마다 스켈레톤 33행과 사지 4행이 존재합니다. 미검출은 `detected=false` 및 측정치 NaN(Parquet null)입니다. LH/RH는 wrist/index/pinky, LF/RF는 heel/foot_index를 visibility 가중 평균합니다. 끝점 visibility 역시 visibility 가중 평균이며 가중치 합이 0이면 좌표와 visibility 모두 null입니다. raw 값에는 스무딩을 적용하지 않습니다.

`type`: jug/crimp/sloper/pinch/pocket/volume/foot_chip/unknown. `pull_dir`: N/NE/E/SE/S/SW/W/NW/any/unknown. `is_route`, `start`, `finish`는 bool 또는 null입니다.

`n_frames`는 실제 전체 디코딩 수이고 `n_processed_frames`는 stride 적용 후 저장 수입니다. overlay는 전체 프레임을 포함하되 stride로 생략된 프레임에 포즈를 추정하거나 이전 포즈를 복사하지 않습니다. QA MP4는 첫 시각을 0으로 정규화하고 마이크로초 time base로 기록합니다. 마지막 프레임의 표시 길이는 인코더가 정하므로 총 재생 길이에 소폭 차이가 날 수 있습니다.

## 로더와 스무딩

노트북은 상단의 단일 경로 설정 셀을 수정합니다. 추출은 `01_extract_holds_skeleton.ipynb`, QA는 `02_qa_extraction.ipynb`, 후속 실험은 `_template_experiment.ipynb`에서 시작합니다. QA와 템플릿은 **저장된 결과만** 사용하므로 원본 영상/모델 없이 동작합니다.

```python
from climbexp.io_data import load_video_bundle
from climbexp.pose import smooth_limbs

bundle = load_video_bundle(video_id)
# 별도 결과만 저장. raw limbs.parquet는 덮어쓰지 않습니다.
smoothed = smooth_limbs(bundle["limbs"], window=bundle["meta"]["config"]["smoothing"]["window"])
smoothed.to_parquet("limbs_smoothed.parquet", index=False)
```

노트북 밖에서 사용하려면 `python -m pip install -e . --no-deps`로 설치하거나 `src`를 Python 경로에 추가하세요. 스무딩은 결측 구간을 연결하지 않는 중심 이동평균이며 `_smooth` 컬럼만 추가합니다.

## 테스트

```powershell
python -m pytest -q
# 실제 모델 통합 테스트만 실행
python -m pytest -q -m integration
```

모델이 없으면 실제 모델 테스트만 skip됩니다. 합성 VFR/회전 메타데이터 스모크, 프레임 수/스키마, 수동 우선순위, 카메라 이동/판정 불가, 홀드 support/가림 제외, IoU 트랙, 가중 끝점, 캐시, 실패 시 기존 출력 보존을 확인합니다. 임시 폴더가 제한된 환경에서는 `--basetemp=.test-tmp/run`을 지정하고 부모 `.test-tmp`를 먼저 생성하세요.

## 알려진 한계

- **카메라 정합은 호모그래피 하나(프레임 → 0번 프레임)**: 손떨림처럼 회전 위주의 움직임은 입체 벽에서도 맞지만, 카메라 위치가 바뀌는 큰 이동은 시차 오차가 남습니다. 팬·줌(`excluded`)은 따라가지 않으며 벽 모자이크가 필요합니다. `unknown`도 고정으로 간주하면 안 됩니다.
- **2D 영상에서 벽과 골반 사이 거리 미확보**: 이 결과만으로 접촉/물리적 안정성을 확정할 수 없습니다.
- **다인 등장 시 트랙 오류 가능성**: 첫 대상은 가장 큰 bbox이며 이후 IoU로 유지합니다. IoU 실패 프레임은 미검출 처리하고 설정된 gap 이후 재획득합니다. re-ID는 없습니다.
- **world landmarks는 골반 기준 상대 좌표라 벽 좌표계와 직접 대응하지 않음**.
- 사람 마스크는 검출된 포즈 bbox입니다. 검출 누락/가림, `num_poses`보다 많은 사람, bbox 밖 신체 영역은 홀드/카메라 추정에 영향을 줍니다. bbox가 홀드를 넓게 제외할 수도 있습니다.
- 회전은 0/90/180/270도를 지원합니다. 임의 회전/미러링/가변 해상도 영상은 대상이 아닙니다. 정사각 픽셀의 일반적인 휴대폰 영상을 전제로 합니다.
- IoU 병합은 인접 홀드를 합치거나 변화가 큰 박스를 나눌 수 있습니다. QA와 수동 주석으로 확인하세요.
- 입력은 메타데이터 스캔·추론·QA에 걸쳐 재디코딩합니다. 이미지 전체는 메모리에 적재하지 않지만 타임스탬프/랜드마크 표는 메모리에 보관하므로 긴 영상에서는 메모리 사용량이 증가합니다.
- H.264 yuv444p는 원본의 홀수 크기도 보존하지만 일부 플레이어의 호환성이 낮을 수 있습니다. 짝수 크기 영상은 `qa.pixel_format: yuv420p`로 바꿀 수 있습니다.
- 실제 클라이밍 영상과 홀드 학습 가중치는 제공되지 않았으므로 실영상 검출 정확도와 실제 YOLO 가중치 추론은 검증하지 않았습니다.

## 구현 참고

- [MediaPipe Pose Landmarker Python 공식 가이드](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python)
- [PyAV 프레임 및 타임스탬프 문서](https://pyav.org/docs/stable/api/frame.html)
- [Ultralytics 추론 결과 공식 문서](https://docs.ultralytics.com/modes/predict/)
