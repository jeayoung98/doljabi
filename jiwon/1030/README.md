# 10/30 홀드·벽 3D 모델링 비교, 다음 자세 방향 조사

## 홀드 3D 모델링 비교 (VGGT·부조 복원)

- 지라: S15P31A203-300
- VGGT 멀티뷰 복원과 단일 사진 부조(relief) 복원 비교
- 노션: [홀드 3D 모델링 비교 + 물리 시뮬레이션 계수 측정 구상](https://app.notion.com/p/40e239a7dca781a6b423ef78b8358e94)
- 노션: [암장 방문 데이터로 홀드·벽 3D 모델링](https://app.notion.com/p/40e239a7dca781f1af37c1499044d5e5)
- 노션: [홀드 계수 근거 문헌 조사](https://app.notion.com/p/40e239a7dca7812eb3dcf880f7856036)
- 노션: [NVIDIA Cosmos 살펴보기](https://app.notion.com/p/40e239a7dca7818dafa7de1c38925461)
- 노션: [다음 자세 추천 A→B 지도학습 데이터 작업 이유와 의문점](https://app.notion.com/p/40e239a7dca781acbf8af15972e4267a)

| 파일 |
| --- |
| `scripts/mesh3d/vggt_run.py` |
| `scripts/mesh3d/hold_relief.py` |
| `scripts/mesh3d/compare_sketch.py` |

## 그림·화면 모음 (포트폴리오용)

| 파일 | 내용 |
| --- | --- |
| `figures/vggt_vs_relief_all.png` | 홀드 3D 모델링 비교 (VGGT vs 부조) 전체 |
| `figures/vggt_vs_relief_pick.png` | 비교 대표 홀드 |
| `docs/vggt_vs_relief_summary.json` | 비교 수치 |
| `figures/purple_height_full.png` | 보라 문제 벽 높이 지도 |
| `figures/purple_colmap_side.png` | COLMAP 복원 옆모습 (거의 평평함 확인) |
| `figures/relief_01.png` | 부조 방식 홀드 높이 예시 |
