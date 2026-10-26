# 10/26 홀드 라벨링 도구·유형 분류 실험

## 홀드 라벨링 웹 도구와 라벨 스키마

- 지라: S15P31A203-212
- 사진 위에서 홀드 외곽선·유형·방향을 찍는 HTML 라벨러, 이미지 노트
- 노션: [홀드 라벨링 웹·공개 데이터 통합](https://app.notion.com/p/409239a7dca781a89797f8f1a5b58bf9)

| 파일 |
| --- |
| `tools/hold_labeler.html` |
| `tools/image-notes.html` |
| `labels/cvat_labels_v2.json` |
| `labels/schema.json` |

## 홀드 유형 라벨 가이드 v3(7클래스)·방향 가이드 v2

- 지라: S15P31A203-210
- 라벨 기준 문서와 예시 그림

| 파일 |
| --- |
| `labels/guide_holdtype_v3.md` |
| `labels/guide_direction_v2.md` |
| `labels/guide_images/jug_rule1_thick_lip.png` |
| `labels/guide_images/jug_rule2_shadow_from_middle.png` |
| `labels/guide_images/jug_rule3_chalk_on_top.png` |

## 홀드 유형 초기 분류 모델 학습 (7클래스, 평가 벽 G05)

- 지라: S15P31A203-217
- 우리 라벨로 파인튜닝, 벽 단위 평가
- 노션: [홀드 유형 분류 초기 모델 (7클래스, 평가 벽 G05)](https://app.notion.com/p/409239a7dca781628e8bfbfbd15c3d1a)

| 파일 |
| --- |
| `scripts/holdcls_finetune.py` |

## 홀드 유형 준지도 의사 라벨·깊이 채널 실험

- 지라: S15P31A203-220
- 의사 라벨(준지도)과 Depth Anything V2 깊이 채널 효과 검증
- 노션: [홀드 유형 — 외부 데이터·준지도·깊이 채널 시도](https://app.notion.com/p/409239a7dca7815697ecc1ceeca63ad6)

| 파일 |
| --- |
| `scripts/holdcls_semi.py` |
| `scripts/holdcls_depth.py` |

## 볼륨 검출 Mask R-CNN 학습과 규칙 초벌 분류

- 지라: S15P31A203-225
- 홀드·볼륨 Mask R-CNN 학습, 규칙 기반 유형 초벌(rule_preclass)
- 노션: [볼륨 검출 Mask R-CNN과 규칙 초벌](https://app.notion.com/p/409239a7dca781459fcfc2ddec6cc045)

| 파일 |
| --- |
| `scripts/holdvol_maskrcnn.py` |
| `scripts/rule_preclass.py` |

## 홀드 유형 전문가 검증 퀴즈 (200문제)

- 지라: S15P31A203-227
- 클라이머에게 보낼 유형 퀴즈 HTML과 정답 표
- 노션: [홀드 유형 전문가 검증 퀴즈 (200문제)](https://app.notion.com/p/409239a7dca7814b9256cefb2eea602b)

| 파일 |
| --- |
| `tools/hold_type_expert_quiz.html` |
| `data/type_quiz_v3_answers.txt` |

## 그림·화면 모음 (포트폴리오용)

| 파일 | 내용 |
| --- | --- |
| `figures/holdvol_summary.jpg` | 볼륨 Mask R-CNN 결과 모음 |
| `figures/holdvol_G04_053.jpg` | 볼륨 검출 한 장 |
| `figures/rule_preclass_G04_053.jpg` | 볼륨·코딱지(chip) 규칙 사전 분류 |
| `figures/depth_contours.jpg` | 단안 깊이 추정 등고선 (유형 분류 보조 특징 실험) |
| `figures/grid_dots_053.jpg` | 벽 볼트 구멍(T-nut) 자리 검출 (벽 평면·크기 기준점) |
