# 11/09 02.b 민트-주황 벽 3D 구축 + 새 영상 자동추출

- 지라: S15P31A203-462 (정리) · 노션: [11.09 [02.b 민트-주황 벽 3D 구축 + 새 영상 135개 자동추출]](https://app.notion.com/p/11-09-02-b-3D-135-11-08-74069586cf634a7ebb61863a0c9b8476)
- 3D 프로세스 전체 설명은 [`../1103/scripts/mesh3d/README_홀드3D_프로세스.md`](../1103/scripts/mesh3d/README_홀드3D_프로세스.md)

## 1. 02.b 벽(민트 볼륨 + 주황 홀드) 3D

1102 검정·빨강 벽에서 만든 "사진·영상 → COLMAP → LiDAR 로 cm 맞추기 → 홀드 분리" 과정을 두 번째 벽에 적용했습니다.

| 단계 | 내용 | 스크립트 |
| --- | --- | --- |
| 입력 정리 | zip 에 벽 2개가 섞여 있어 민트·주황 벽만 사용. iPhone 근접 영상 8개에서 선명한 프레임 119장 | — |
| COLMAP | 영상이 세 덩어리(메인 68장, v00 31장, v02 10장)로 복원됨 | `../1103/scripts/mesh3d/run_colmap.sh` |
| cm 맞추기 | 사진 모델 기준 LiDAR 배율이 4개 스캔에서 50.8~55.9 로 10% 흔들림 → 비스듬히 찍은 사진 30장이 모델을 뒤틀어(영상과 3cm 어긋남) **사진을 빼고 영상만 사용** | `scripts/mesh3d/lidar_scale_3d.py` |
| 정합 | 정면 사진이 없어 기존 자동 배율 실패 → 3D 점끼리 맞추는 시작값 + **배율 고정 ICP 스캔**을 새로 작성 | `scripts/mesh3d/lidar_align_2d3d.py` |
| 홀드 검출 | 색 기준 조정(주황 색상 0.125까지, 초크 묻은 민트 채도 0.065), 후보 15개 → 11개 확정 | `scripts/mesh3d/hold_lift.py --colors mint,orange`, `hold_select.py`, `b_review_sheet.py` |

결과: **28.75 cm/unit (±2%)**, LiDAR 와 중앙 거리 1.2cm, v00 덩어리도 1cm 안 81%. 오버행 약 22°, y 축 = 실제 중력 위쪽.

그림 (`results/b_mintorange/`)

| 그림 | 보여 주는 것 |
| --- | --- |
| `wall_rotate.gif` | 완성한 벽 3D 회전 |
| `scale_check_l1/l2/l3/l7.png` | LiDAR 스캔 4개와 사진 모델 배율 비교 (사진 모델 뒤틀림 확인) |
| `dbg_photo_views.png`, `dbg_lidar_top.png` | 사진 촬영 각도 분포, LiDAR 위에서 본 모습 |
| `holds_*_overview.png`, `holds_*_crops.png` | 영상 덩어리별 홀드 후보 (색 분리 결과) |
| `holds_3d_check.png`, `dbg_holds_now/new.png`, `dbg_raw_hold_pts.png` | 확정 홀드 3D 확인, 색 기준 바꾸기 전후 |

`results/b_mintorange/*.json` 은 정합·배율 수치(`align_*`, `scale_*`, `lidar_fit_*`, `candidates_lidar`), `results/bkred_sim_export_README.md` 는 같은 날 팀원 질문(1102 검정·빨강 벽 좌표계·홀드·카메라)에 답하며 만든 시뮬 전달 안내입니다.

## 2. 동작 시퀀스 라벨링 운영 + 새 영상 자동추출

- `scripts/seq_local_run.py`: 드라이브 새 폴더 영상(135개)을 로컬 GPU 로 받아 자세 추출 → 동작 자동 제안 → 라벨 시트에 올림
- `scripts/seq_watch.py`: 시트를 보며 새 영상·지운 영상을 동기화 (시트 토큰은 `seq_labeler_server.py` 의 `SHEET_TOKEN` 을 읽음, 저장소에는 값 없음)
