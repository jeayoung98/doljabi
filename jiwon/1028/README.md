# 10/28 홀드 힘 방향 (외곽선 방식)

## 외곽선 힘방향 8방향 기본 방식과 검수 화면

- 지라: S15P31A203-229
- 홀드 외곽선에서 8방향 당김/밀기 힘 방향을 뽑고 검수 HTML 생성

| 파일 |
| --- |
| `scripts/force_dir/force8.py` |
| `scripts/force_dir/outline_base.py` |
| `scripts/force_dir/outline_base_template.html` |
| `scripts/force_dir/force_review.py` |
| `scripts/force_dir/review_template.html` |
| `scripts/force_dir/build_review.py` |
| `results/force8_purple.json` |
| `results/force8_types.json` |
| `results/force8_white.json` |
| `results/force8_보라홀드문제_기본.json` |
| `results/force8_하얀색문제_기본.json` |

## 외곽선 힘방향 단계 계수 방식 (보라홀드문제)

- 지라: S15P31A203-230
- 중력·유형·외곽선 층을 쌓아 단계별 계수를 매기는 방식

| 파일 |
| --- |
| `scripts/force_dir/cfg_purple.py` |
| `scripts/force_dir/cfg_purple_layers.py` |
| `scripts/force_dir/layers_figures.py` |
| `scripts/force_dir/layers_from_suggest.py` |
| `scripts/force_dir/layers_report.py` |
| `scripts/force_dir/outline_layers.py` |
| `scripts/force_dir/outline_layers_template.html` |
| `results/보라홀드문제_외곽선힘방향_단계계수_결과.json` |
| `results/보라홀드문제_외곽선힘방향_단계계수_결과.md` |

## 홀드 힘 방향 라벨 기준 v1 (작업 가이드)

- 지라: S15P31A203-228
- 힘 방향 라벨 작업 기준
- 노션: [홀드 힘 방향 라벨 기준 v1 (작업 가이드)](https://app.notion.com/p/40e239a7dca78143ae2cc29d51a4da22)

| 파일 |
| --- |
| `labels/guide_force_direction_v1.md` |

## 홀드 검출 총정리 Q&A와 그림

- 지라: S15P31A203-209
- 홀드 검출 모델·학습·검증 Q&A 페이지 원고와 그림 생성 코드
- 노션: [홀드 검출 총정리 — 모델·학습·검증 Q&A](https://app.notion.com/p/40e239a7dca78112a060e5a2fc9b31f0)

| 파일 |
| --- |
| `scripts/notion_qa_figs.py` |
| `results/notion_qa/page.md` |
| `results/notion_qa/fig1_data.png` |
| `results/notion_qa/fig2_lr_loss.png` |
| `results/notion_qa/fig3_results.png` |
| `results/notion_qa/fig4_recall.png` |
| `results/notion_qa/fig5_curve.png` |

## 그림·화면 모음 (포트폴리오용)

| 파일 | 내용 |
| --- | --- |
| `figures/force8_types.png` | 8방향 힘 표시: 유형별 예시 |
| `figures/force8_white.png` | 8방향 힘 표시: 하얀색 문제 |
| `viewers/보라_외곽선힘방향_기본.html` | 외곽선 힘 방향 화면 (기본, 보라 문제) — 브라우저로 열기 |
| `viewers/보라_외곽선힘방향_단계계수.html` | 외곽선 힘 방향 + 단계 계수 화면 (보라 문제) |
| `viewers/보라_외곽선힘방향_검수.html` | 외곽선 힘 방향 검수 화면 |
| `viewers/하얀_외곽선힘방향_기본.html` | 외곽선 힘 방향 화면 (하얀색 문제) |
| `docs/보라_단계계수_결과.md` | 단계 계수 라벨 결과 정리 |
