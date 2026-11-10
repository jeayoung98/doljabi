# 검증 기록

Python 3.11.16 / Windows / CPU에서 실행했습니다.

## 테스트 생성 태스크

대상: 영상 회전/실제 시각, 포즈·사지 변환, 카메라 검사, 홀드 임포트/병합, 스키마/저장·로드, CLI 파이프라인.

요구사항: pytest fixture로 합성 VFR 영상을 생성하고 정상·예외 케이스를 검증합니다. 실제 모델 없는 단위 테스트와 실제 MediaPipe 모델 통합 테스트를 구별합니다.

작성 파일: `tests/conftest.py`, `tests/test_components.py`, `tests/test_pipeline.py`.

검증 명령: `python -m pytest -q --basetemp=.test-tmp/run5 --tb=short -W ignore::DeprecationWarning`.

결과: **16 passed**, skip 없음. 커버리지 퍼센트는 측정하지 않았습니다.

## RTX 4050 / 홀드 모델

- NVIDIA GeForce RTX 4050 Laptop GPU 6GB 및 드라이버 591.44 확인.
- CPU 전용 PyTorch를 `torch 2.7.1+cu128`, `torchvision 0.22.1+cu128`로 교체.
- `torch.cuda.is_available() == True` 확인.
- `yolov8n-freeclimbs-detect-2.pt`를 기본 홀드 모델로 설치.
- `videos/test_1.mp4` 첫 프레임을 CUDA GPU 0, FP16, 2560 입력으로 추론: 홀드 74개, 최대 CUDA 할당 약 204MB.
- MediaPipe Tasks의 Windows GPU delegate는 `NotImplementedError: GPU Delegate is not yet supported for Windows`로 실제 확인. 요구된 MediaPipe Pose를 유지하기 위해 자세는 CPU, YOLO 홀드는 GPU로 구성.
- 변경 후 전체 테스트 재실행: **16 passed**.

## 실제 실행

- 공식 `pose_landmarker_heavy.task` 다운로드 및 CPU 추론 성공.
- `scripts/extract.py`에 회전 합성 영상과 수동 홀드 JSON을 전달하여 전체 출력 생성 성공.
- 출력 video_id: `synthetic_rotated_7a0892b7`.
- 입력 coded 320×240, 표시/출력 240×320, 시계 방향 90도 회전 확인.
- 8프레임, 실제 시각 `[0, 40, 90, 130, 200, 240, 310, 350]` ms 확인.
- 오버레이에서도 8프레임 및 동일 표시 시각을 확인.
- 전체 스켈레톤 264행, 사지 32행, 수동 홀드 1개. 사람이 없는 합성 영상이므로 포즈 미검출은 예상 결과입니다.
- 저장·재로드 스키마 검증 통과. `--force` 재생성 및 기본 캐시 건너뛰기 확인.
- 노트북 3개를 현재 가상환경 커널에서 처음부터 끝까지 실행하고 출력이 포함된 상태로 저장.
- 노트북에서 추출한 PNG를 열어 오버레이 방향, 홀드 라벨/지도, 시간축 및 미검출 안내를 시각적으로 확인.

## 검증 범위의 한계

실제 클라이밍 원본 영상과 학습된 홀드 가중치는 제공되지 않았습니다. 실영상 포즈 정확도, 실제 YOLO 추론, GPU 실행은 검증하지 않았습니다. YOLO 결과 변환과 가림 제외, 샘플/병합/support, 빈 벽 우선 처리는 모의 검출 결과로 테스트했습니다. 양성 포즈의 좌표/세계좌표 변환과 정수 시각 조정도 모의 MediaPipe 결과로 별도 검증했습니다.

## SAM 홀드 외곽선 (2026-10-19)

- `src/climbexp/segment.py` 추가, `pipeline.py`, `config.py`, `viz.py`, `configs/default.yaml` 수정. 수정 전 파일은 `.test-tmp/backup_pre_sam/`에 보관.
- Python 3.11, requirements.txt 고정 버전 환경(Linux CPU)에서 `pytest -m "not integration"`: **20 passed**. 새 테스트 `tests/test_segment.py` 5개(프레임 선택, 미검출 프레임 제외, 마스크 번짐 절단, 실패 시 박스 유지, 가짜 SAM으로 파이프라인 연결).
- test_2 실데이터: 기존 `holds.json` 192개 + 프레임 5장(0, 260, 520, 780, 1041)으로 MobileSAM CPU 실행. 192개 모두 외곽선 생성, 마스크/박스 면적비 중앙값 0.68(5% 0.43, 95% 0.82), 2코어 CPU 약 80초. 결과는 `data/processed/test_2_2cd421fa/qa/_sam_probe_mobile_sam.jpg`.
- 프레임 0은 등반자가 있는데 포즈 미검출이어서, 처음 구현에서는 "가림 없음"으로 판단해 192개 전부 이 프레임에서 땄음. 미검출 프레임을 후보에서 빼도록 수정한 뒤 1041/260/520/780 프레임으로 분산됨.
- SAM2.1-b는 8GB RAM CPU 환경에서 메모리 부족으로 종료되어 검증하지 못함. RTX 4050 GPU에서 별도 확인 필요.
- 미검증: 실제 Windows GPU에서의 전체 `extract.py` 실행.

## 무게중심 궤적 실험 (2026-10-19)

- `src/climbexp/com.py`, `notebooks/03_com_trajectory.ipynb`(생성 스크립트 `scripts/build_com_notebook.py`), `tests/test_com.py` 추가. 기존 파일은 수정하지 않음.
- 분절법, de Leva(1996) 질량비와 분절 내 무게중심 위치(값은 Duarte BMC 노트북의 de Leva 표와 대조). 키 px는 Drillis and Contini 분절/키 비율로 추정.
- 테스트: 전체 `pytest -m "not integration"` **26 passed** (새 6개: 질량비 합, 대칭 자세 중심, 미검출 NaN, 가린 팔 신뢰도, 정확한 분절 길이로 키 복원, 가린 손이 정지 구간을 막지 않음).
- 노트북을 Python 3.11 고정 버전 환경에서 처음부터 끝까지 실행해 출력 포함 저장. 결과는 `data/processed/test_2_2cd421fa/experiments/com/`.
- test_2 결과: 키 px 434(분절별 377~437, 위팔만 13% 짧음), 높이 구간별 417/423/426px로 원근 변화 약 2%. world 좌표 기반 키는 분절별 1.15~1.93m로 불일치. 신뢰도 중앙값 0.92, 0.8 미만 프레임 24%. 최대 상승 키의 119%, 정지 구간 10개(합 21.6초).
- 처음 오버레이를 plain OpenCV로 디코딩했을 때 회전 메타데이터가 적용되지 않아(가로 1920×1080) 좌표가 어긋났음. 프로젝트의 `io_video.iter_frames`로 바꿔 해결.

## 폴더 일괄 실행 (2026-10-19)

- `src/climbexp/batch.py`, `src/climbexp/com_experiment.py`, `scripts/batch_extract.py`, `tests/test_batch.py` 추가. 노트북 03은 같은 `run_com_experiment`를 호출하도록 다시 생성(출력 없는 상태, 직접 실행 필요). 기존 추출 코드는 수정하지 않음.
- 테스트: 전체 `pytest -m "not integration"` **28 passed**. 새 테스트는 손상 파일이 섞인 폴더에서 나머지 영상이 계속 처리되는지, 홀드 모델을 한 번만 불러오는지, 리포트와 오류 로그, 사람 없는 영상의 무게중심 단계(`no_pose`), climbers CSV 읽기를 확인.
- 실제 모델로 test_1, test_2 일괄 실행은 하지 않음. 작업 환경(Linux CPU, PyAV 14.2)에서 test_1(HEVC)이 디코딩 단계에서 멈추는 현상이 있었음. 같은 파일이 Windows에서는 이미 정상 추출됐으므로 환경 문제로 보이지만, 배치 중 한 영상이 멈추면 뒤 영상도 멈춘다는 점은 알려진 한계(영상별 시간 제한 없음).

## 접촉 상태 시퀀스 (2026-10-19)

- `src/climbexp/contacts.py`(규칙), `src/climbexp/contact_experiment.py`(실행과 저장), `notebooks/04_contacts.ipynb`(생성 스크립트 `scripts/build_contacts_notebook.py`), `tests/test_contacts.py` 추가. 배치에 `--contacts`, `--contacts-video` 추가.
- 테스트: 전체 `pytest -m "not integration"` **32 passed**. 새 테스트는 박스 모서리는 접촉이 아니고 외곽선 안은 접촉인지, 가려진 구간의 홀드 추정, 짧은 접촉 제거, 무브 추출, 수동 라벨 평가를 확인.
- test_2 실행: 기존 `holds.json`에는 외곽선이 없어서 MobileSAM 시험 결과(`holds_sam_probe.json`, 홀드 ID 동일)로 실행. 결과는 `experiments/contacts/`.
  - 손 판단 보류(`unknown`) 비율: 왼손 48%, 오른손 76%(visibility 0.5 기준). 0.3으로 낮추면 오른손 48%. 발은 0~12%.
  - 무브 20개(같은 홀드 다시 잡기 6개 제외), 그중 6개는 이동 시간이 150ms 미만이라 이웃 홀드 사이 판정 흔들림 의심.
  - 박스로 계산하면 발이 홀드 위로 잡히는 비율이 오른발 68% → 76%로 늘고 무브가 23개로 늘어 외곽선 효과를 확인.
  - 왼쪽 관절이 화면 왼쪽에 있는 비율: 손 100%, 발 97%. 등을 보이는 촬영에서 좌우가 뒤집히지 않음.
- 정답 비교는 아직 없음. `labels_template.csv`(93프레임)를 채워 `labels_filled.csv`로 저장하면 노트북 5번 셀이 손발별 일치도, 접촉 재현율과 정밀도를 계산함.

## 자세 구간 표현과 결과 폴더 권한 (2026-10-20)

- `src/climbexp/stances.py`, `scripts/stance_corpus.py`, `tests/test_stances.py` 추가. 전체 `pytest -m "not integration"` **34 passed**.
- test_2: 자세 구간 10개, 무브 9개. 구간 단위 접촉은 같은 visibility 기준(0.5)에서 오른손 판단 보류를 82%에서 42%로, 왼손을 40%에서 37%로 줄임(구간 내부 시간 기준). 기준 0.3이면 32%, 27%.
- `pipeline.py`: 임시 폴더를 `tempfile.mkdtemp`(모드 0o700) 대신 일반 `mkdir`로 만들도록 변경. Windows 파이썬에서 0o700이 소유자 전용 ACL이 되어, 이름을 바꾼 결과 폴더를 다른 도구가 읽지 못했음. 이미 만든 폴더는 `icacls data\processed /reset /T /Q`로 상속 권한을 되돌림.

## 처리 속도 개선 (2026-10-20)

- 배경: 4K 60fps 영상이 프레임당 0.9~1.6초 걸림. 무거운 작업은 모델이 아니라 CPU 디코딩(영상당 4~5회)과 QA 오버레이 인코딩(원본 크기 yuv444p)이었고, GPU는 YOLO와 SAM(영상당 수십 프레임)에만 쓰임. Windows용 MediaPipe는 GPU 미지원.
- 변경: 디코딩 프레임 단위 멀티스레드(`thread_type="AUTO"`), 메타데이터 확인 단계에서 이미지 변환 제거, 포즈 입력 긴 변 최대 1920(`pose.max_input_side`, 1080p 이하 영상은 결과 동일), QA 오버레이 긴 변 최대 1280에 yuv420p, crf 23, veryfast(`qa.max_side`, `qa.preset`).
- 2코어 Linux에서 test_2(1080p) 측정: 디코딩+변환 29.8 → 21.4ms/프레임, QA 인코딩 83.6 → 19.0ms/프레임. 4K에서는 인코딩 화소가 4배라 차이가 더 큼. 코어가 많은 노트북에서는 디코딩 개선 폭도 더 클 것으로 예상(미측정).
- 테스트 44 passed (포즈 입력 축소 후 좌표가 원본 px로 유지되는지, 오버레이 크기 상한과 짝수 처리 추가).
- 주의: 4K 영상은 이전 결과와 포즈 입력 해상도가 달라 관절 좌표가 아주 조금 다를 수 있음(모델 내부 입력은 어차피 약 256px).
