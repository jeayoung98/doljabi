# wallmesh — 1102 A벽 메시 정합·홀드 라벨

`1102암장_벽메시` zip(1~7단계)과 `hold_editor.html` 의 메시를 A벽 `wall_frame.json` 좌표에 맞추고,
편집기 면 라벨을 `holds_3d.json` 홀드 ID로 다시 매긴다. Jira: S15P31A203-315

데이터는 커밋하지 않는다. 경로는 인자로 받는다.

| 인자 | 내용 |
| --- | --- |
| `<wallmesh>` | zip 의 5·6·6-1·7단계를 푼 폴더 (`5_cm_30만.ply`, `6-1_벽홀드나눔/`, `7_편집기원본_10만.ply`, `7_편집기원본_10만_facehold.npy`) |
| `<aligned>` | `analysis/incoming/1102_a벽/aligned` (`wall_frame.json`, `holds_3d.json`, `wall_7163__to__Copy_of_5.glb`) |

실행 순서 (open3d·trimesh·scipy·matplotlib 필요, `python -I`):

```bash
python -I register_wallmesh.py <wallmesh> <aligned>        # → <wallmesh>/registration/transform.json, hold_map.json, report.txt
python -I check_registration.py <wallmesh> <aligned>       # 벽 면 방향 vs 패널, 메시 밖 holds_3d
python -I relabel_from_holds3d.py <wallmesh> <aligned> <hold_editor.html>   # → facehold_holds3d.npy, <wallmesh>/hold_editor_holds3d.html
python -I leftover_stats.py <wallmesh> <aligned>           # holds_3d 와 안 이어진 옛 덩어리 검토표
```

`inspect_wallmesh.py`, `match_panels.py` 는 처음 확인용 (메시 크기·홀드 수, 메시 = 패널 0+1 인지).

## 결과 (11/03)

- 메시는 A벽 패널 0 + 패널 1. 패널 2(51.7°)는 거의 없다.
- 정합: 스케일 0.9845 (메시 cm 가 1.5% 큼), 거리 중간값 0.8 cm, 3 cm 안 87%, 10 cm 안 99%. 초기값 10개가 모두 같은 결과로 수렴.
- 메시 +y 축은 연직에서 11.2° (패널 0 판 방향). 실제 기울기는 `wall_frame` 값: 패널 0 10.6°, 패널 1 22.9°.
- 메시가 덮지 않는 곳: 패널 0 오른쪽(벽 x > 약 0.8 m), 패널 1 왼쪽 위. holds_3d 44개가 여기 있다.
- 다시 매긴 라벨: `1000 + holds_3d id`. 106개가 면을 받았다. 윤곽 밖 면은 옛 편집기 번호(1~75)를 그대로 둔다 = 검토 대상.
  - 꼭짓점 셋이 다 윤곽 안인 면만 붙인다 (4단계 구멍 메움의 길쭉한 삼각형 제외). 삼각형보다 작은 홀드는 꼭짓점 하나만 안이어도 붙인다.
  - 남은 큰 덩어리: 16+49 = 패널 접힘선을 따라 내려가는 띠(벽으로 추정), 69 = holds_3d 18(돌출 3.4 cm)과 크기 불일치(메시 약 16 cm).
