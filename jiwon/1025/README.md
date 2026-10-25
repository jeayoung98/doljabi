# 10/25 홀드 데이터셋 준비·PanClimb 분류기

## 작업 환경과 홀드 데이터셋 변환·검사 스크립트

- 지라: S15P31A203-211
- CVAT·VIA 라벨을 COCO로 바꾸고, 데이터셋 검사·평가 분할·초벌 라벨·작업자 일치도를 계산

| 파일 |
| --- |
| `requirements.txt` |
| `scripts/check_dataset.py` |
| `scripts/cvat_to_coco.py` |
| `scripts/via_to_coco.py` |
| `scripts/split_eval.py` |
| `scripts/prelabel.py` |
| `scripts/agreement.py` |
| `labels/cvat_labels.json` |
| `data/split.json` |

## PanClimb 12클래스 홀드 분류기 학습·우리 벽 적용

- 지라: S15P31A203-222
- PanClimb 공개 데이터로 ResNet50 12클래스 분류기를 학습하고 우리 암장 사진에 적용
- 노션: [PanClimb 12클래스 홀드 분류기 (ResNet50)](https://app.notion.com/p/409239a7dca7816a8983e1d0570f10d2)

| 파일 |
| --- |
| `scripts/holdcls_train.py` |
| `scripts/holdcls_apply.py` |

## 홀드 당김 방향 자동 추정 1차와 방향 라벨 가이드 v1

- 지라: S15P31A203-208
- 홀드 축·입술 그림자로 당김 방향을 규칙 추정

| 파일 |
| --- |
| `scripts/auto_direction.py` |
| `scripts/lip_shading_check.py` |
| `labels/guide_direction_v1.md` |

## 그림·화면 모음 (포트폴리오용)

| 파일 | 내용 |
| --- | --- |
| `figures/holdcls_G04_053.jpg` | PanClimb 12클래스 분류기를 우리 벽 사진에 적용한 결과 |
| `figures/holdcls_G08_0510.jpg` | 같은 분류기, 다른 벽 |
| `figures/direction_G04_053.jpg` | 당김 방향 자동 추정 1차 (홀드 축 규칙) |
| `figures/direction_G08_0510.jpg` | 당김 방향 자동 추정 1차, 다른 벽 |
| `figures/axis_rule_053.jpg` | 홀드 축(긴 방향)으로 방향을 정하는 규칙 설명 그림 |
| `figures/empty_walls_groups.jpg` | 벽 사진을 벽(G01~G10)별로 묶은 데이터 현황, 사람이 가린 사진(빨강)은 제외 |
| `figures/prelabel_G05_104.jpg` | 초벌 라벨(자동 분할) 미리보기 |
