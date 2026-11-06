# 11/06 홀드 순위·전체 자세 후보 생성기·맥락 실험

> 이 폴더 스크립트는 `../1105/scripts`의 `nm_dataset`·`nm_experiments`·`nm_experiments2`를 import 합니다. 실행하려면 두 `scripts` 폴더를 한곳에 두세요.

## 검토 영상 일괄 받기와 여러 장면 홀드 지도

- 지라: S15P31A203-342
- 드라이브에서 검토 영상 95개 받기, YOLO + Mask R-CNN 홀드를 ORB 호모그래피로 여러 장면 합침
- 노션: [11.05 [다음자세 추천 실험 갈래들] (개인 노션, 하위 00~14)](https://app.notion.com/p/11-05-40f618022e3a80d0997be2eed528c938)

| 파일 |
| --- |
| `scripts/nm_fetch_videos.py` |
| `scripts/nm_holdmap.py` |
| `results/run_log_fetch.txt` |
| `results/run_log_holdmap.txt` |
| `results/run_log_holdmap2.txt` |

## 홀드 후보 순위 모델

- 지라: S15P31A203-342
- 손발마다 갈 만한 홀드에 순위를 매기는 트리 모델 (손발을 알려주면 후보3 30%→50%)

| 파일 |
| --- |
| `scripts/nm_holdrank.py` |
| `results/holdrank.json` |
| `results/run_log_holdrank.txt` |

## 전체 자세 후보 생성기 (홀드·벽·허공 접촉 + 확률)

- 지라: S15P31A203-342
- 조합 × 접촉 × 위치 후보와 확률, 벽·허공 자리 보장, 주변 홀드·문제 홀드 색 비교, 단계별 진단

| 파일 |
| --- |
| `scripts/nm_fullpose.py` |
| `scripts/nm_holdcolor.py` |
| `results/fullpose.json` |
| `results/run_log_fullpose.txt` |
| `results/run_log_fullpose2.txt` |
| `results/run_log_fullpose3.txt` |
| `results/run_log_fullpose4.txt` |
| `results/run_log_holdcolor.txt` |

## 팀원 스켈레톤(133점) 적용과 손발 방향 특징

- 지라: S15P31A203-342
- YOLO 대신 팀원 스켈레톤으로 관절·참고 위치, 손발 방향 추가 비교

| 파일 |
| --- |
| `results/fullpose_skel.json` |
| `results/fullpose_skel_dir.json` |
| `results/run_log_fullpose_skel.txt` |
| `results/run_log_fullpose_skel_dir.txt` |
