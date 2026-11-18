# 서버(Jupyter) 실행 결과 — 벽 1102-01, 재영 체형

전부 `run_view.py`로 돌린 결과다. 압축을 풀어 각 폴더를 `merge_view.py <폴더> <뷰어 폴더>`로 뷰어에 합치면 3D로 볼 수 있다(HANDOVER.md 4절).
폴더마다 `manifest.js`(전체 판정 목록), `data/<id>.js`(뷰어용 자세), `raw/<id>/`(요청·응답 원본)가 있다.

| 파일 / 폴더 | 내용 | 규칙 | 날짜 |
|---|---|---|---|
| `out_view_기본규칙75개.zip` | 재영님 75개(실제 12 + 공중 발 추정 5 + 후보 58) | 기본(`cos`) | 11/13 |
| `서버결과_1113-1115.zip` / `out_view_base` | 위와 같은 75개(서버 쪽 사본) | 기본(`cos`) | 11/13 |
| `서버결과_1113-1115.zip` / `out_none` | 재영님 75개 | 손 방향 감소 끔(`SIM2_GRIP=none`) | 11/13 |
| `서버결과_1113-1115.zip` / `out_sure_base`, `out_sure_none` | 확실한 실패 10개 | 기본 / `none` | 11/14 |
| `서버결과_1113-1115.zip` / `out_synth_base`, `out_synth_none` | 합성 200개(P1 54, P2 46, P3 50, P4 50) | 기본 / `none` | 11/15 |
| `서버결과_1113-1115.zip` / `out_handfit`, `out_handfit2` | 손 위치 옵션(`SIM2_HANDFIT=1`): 실제 12 + 추정 5 + 확실한 실패 10(handfit2는 8) | 기본(`cos`) | 11/15 |
| `서버결과_1113-1115.zip` / `logs/` | 각 실행 로그 | | |
| `jaeyoung_run.md`, `jaeyoung_run_none.md` | 재영님 75개 요약 표(`make_table.py`) | 기본 / `none` | 11/13 |

숫자 해석은 `../HANDOVER.md` 6절, 7-추가 절에 있다.
