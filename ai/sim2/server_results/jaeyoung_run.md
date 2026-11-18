# 재영님 70개 (실제 12 + 후보 58), 벽 1102-01-P2 (빨강), 재영 체형 — 서버 실행 결과

① 실제 12개: 동적 5 · 통과 4 · 채점 안 함 2 · 실패 1 | 가능(통과·경계·동적) 9/12 = 75% · 통과만 4/12 = 33%
② 후보 58개: 동적 24 · 통과 15 · 경계 10 · 실패 8 · 미실행 1
③ 우리 판정 vs 재영님 coarse_pass: 23/57 일치 (거름 통과인데 우리 불가 1, 걸러졌는데 우리 가능 33)
(공중 발을 '벽 위 자리 추정'으로 바꿔 돌린 12개: 동적 3 · 실패 2 | 가능(통과·경계·동적) 3/5 = 60% · 통과만 0/5 = 0%)

## 실제 동작 12개 (성공한 동작)
| 번호 | 움직인 팔다리 | 판정 | 부하 | 이유 | 시작 자세 |
|---|---|---|---|---|---|
| real_01 | lh | 동적 | 1.63 | 세 점으로 정적 불가 → 동적 동작 필요 (R_hip_abd, t=1.63) | 풀림 |
| real_02 | rh | 통과 | 0.96 |  | 풀림 |
| real_03 | lf+rf | 동적 | 1.23 | 세 점으로 정적 불가 → 동적 동작 필요 (L_shoulder_abd, t=1.23) · 순서 2가지를 시도 | 풀림 |
| real_04 | lh | 채점 안 함 | - | 현재 자세를 풀지 못해 채점하지 않음 | 못 풂 |
| real_05 | lf | 채점 안 함 | - | 현재 자세를 풀지 못해 채점하지 않음 | 못 풂 |
| real_06 | rh | 통과 | 0.79 |  | 풀림 |
| real_07 | lh+lf | 실패 | - | 손발 이탈 2 cm · 순서 2가지를 시도한 것 중 가장 나은 결과 | 풀림 |
| real_08 | lf | 동적 | 1.22 | 세 점으로 정적 불가 → 동적 동작 필요 (R_shoulder_flex, t=1.22) | 풀림 |
| real_09 | rh | 동적 | 2.91 | 세 점으로 정적 불가 → 동적 동작 필요 (R_hip_flex, t=2.91) | 풀림 |
| real_10 | lf | 통과 | 0.87 |  | 풀림 |
| real_11 | lh | 동적 | 1.88 | 세 점으로 정적 불가 → 동적 동작 필요 (R_hip_abd, t=1.88) | 풀림 |
| real_12 | rh | 통과 | 0.69 |  | 풀림 |
| realg_03 | lf+rf | 동적 | 1.72 | 세 점으로 정적 불가 → 동적 동작 필요 (L_shoulder_abd, t=1.23) · 순서 2가지를 시도 | 풀림 |
| realg_04 | lh | 동적 | 1.42 | 세 점으로 정적 불가 → 동적 동작 필요 (R_shoulder_abd, t=1.42) | 풀림 |
| realg_05 | lf | 실패 | - | 닿지 않음 (8 cm 모자람, 나머지 세 점 고정) | 풀림 |
| realg_07 | lh+lf | 실패 | - | 몸을 끝까지 뻗어도 손발을 동시에 못 잡음 (잡은 손발이 1.9 cm 밀림) · 순서 2가지를 시도한 것 중 | 풀림 |
| realg_08 | lf | 동적 | 1.49 | 세 점으로 정적 불가 → 동적 동작 필요 (R_shoulder_flex, t=1.49) | 풀림 |

## 재영님 거름과 다른 후보
- s8 #3 오른발 → #106 (jug, 1.99 m): pass(재영 거름 통과) / 우리 실패  잡은 뒤 못 버팀 (R_shoulder_flex, t=1.18)
- s1 #3 왼손 → #106 (jug, 1.99 m), 오른손 → #110 (jug, 1.76 m): 걸러짐: A not human / 우리 동적 1.28 세 점으로 정적 불가 → 동적 동작 필요 (R_ankle, t=1.28) · 순서 2가지를
- s1 #4 왼손 → #113 (jug, 2.34 m), 오른발 → 허공: 걸러짐: A not human / 우리 동적 1.29 세 점으로 정적 불가 → 동적 동작 필요 (R_ankle, t=1.29) · 순서 2가지를
- s2 #2 오른발 → #99 (volume, 1.05 m): 걸러짐: release: unreachable / 우리 통과 0.78 
- s2 #3 오른발 → #99 (volume, 1.05 m): 걸러짐: release: unreachable / 우리 통과 0.78 
- s2 #5 왼손 → #113 (jug, 2.34 m): 걸러짐: transit: not human / 우리 통과 0.81 
- s2 #6 오른발 → #99 (volume, 1.05 m): 걸러짐: release: unreachable / 우리 통과 0.78 
- s3 #3 왼손 → #113 (jug, 2.34 m): 걸러짐: A not human / 우리 통과 0.99 
- s3 #4 오른손 → #113 (jug, 2.34 m), 오른발 → 허공: 걸러짐: A not human / 우리 경계 1.07 한계 7% 초과 (L_shoulder_abd) · 한계값 오차 범위 안 · 순서 2가지를 
- s4 #0 오른손 → #112 (jug, 2.73 m): 걸러짐: release: unreachable / 우리 동적 1.42 세 점으로 정적 불가 → 동적 동작 필요 (L_shoulder_rot, t=1.42)
- s4 #1 오른손 → #109 (jug, 2.73 m): 걸러짐: release: not human / 우리 동적 1.92 세 점으로 정적 불가 → 동적 동작 필요 (L_elbow, t=1.92)
- s4 #2 왼손 → #109 (jug, 2.73 m): 걸러짐: release: no static balance / 우리 경계 1.15 한계 15% 초과 (R_shoulder_rot) · 한계값 오차 범위 안
- s4 #4 왼손 → #113 (jug, 2.34 m): 걸러짐: release: no static balance / 우리 경계 1.14 한계 14% 초과 (R_shoulder_abd) · 한계값 오차 범위 안
- s5 #2 오른발 → #110 (jug, 1.76 m): 걸러짐: transit: not human / 우리 통과 0.54 
- s5 #4 오른손 → #112 (jug, 2.73 m): 걸러짐: release: no static balance / 우리 통과 0.59 
- s5 #5 오른손 → #109 (jug, 2.73 m): 걸러짐: release: torque over limit / 우리 통과 0.62 
- s6 #2 왼손 → 새 #n1 (jug, 3.32 m): 걸러짐: release: no static balance / 우리 동적 2.4 세 점으로 정적 불가 → 동적 동작 필요 (R_shoulder_abd, t=2.4)
- s6 #4 왼손 → #112 (jug, 2.73 m), 왼발 → #116 (jug, 1.46 m): 걸러짐: release: no static balance / 우리 동적 1.18 세 점으로 정적 불가 → 동적 동작 필요 (L_hip_abd, t=1.18) · 순서 2가
- s6 #5 왼발 → #110 (jug, 1.76 m), 오른발 → #110 (jug, 1.76 m): 걸러짐: release: no static balance / 우리 동적 1.32 세 점으로 정적 불가 → 동적 동작 필요 (R_shoulder_flex, t=1.32) ·
- s6 #6 왼발 → #106 (jug, 1.99 m), 오른발 → #106 (jug, 1.99 m): 걸러짐: release: no static balance / 우리 동적 1.28 세 점으로 정적 불가 → 동적 동작 필요 (L_shoulder_abd, t=1.28) · 
- s6 #7 오른손 → #2 (jug, 3.03 m): 걸러짐: release: no static balance / 우리 동적  세 점으로 정적 불가 → 동적 동작 필요 (균형 불가, t=inf)
- s6 #8 오른손 → 새 #n2 (jug, 2.88 m): 걸러짐: release: no static balance / 우리 동적  세 점으로 정적 불가 → 동적 동작 필요 (균형 불가, t=inf)
- s7 #0 왼손 → 새 #n1 (jug, 3.32 m): 걸러짐: release: no static balance / 우리 경계 1.14 한계 14% 초과 (R_shoulder_abd) · 한계값 오차 범위 안
- s7 #5 왼손 → #112 (jug, 2.73 m): 걸러짐: release: unreachable / 우리 경계 1.02 한계 2% 초과 (L_knee) · 한계값 오차 범위 안
- s8 #0 왼손 → 새 #n1 (jug, 3.32 m): 걸러짐: A not human / 우리 동적 1.9 세 점으로 정적 불가 → 동적 동작 필요 (R_shoulder_rot, t=1.9)
- s8 #2 왼발 → #113 (jug, 2.34 m): 걸러짐: A not human / 우리 동적 1.57 세 점으로 정적 불가 → 동적 동작 필요 (R_shoulder_flex, t=1.57)
- s8 #4 오른손 → #2 (jug, 3.03 m): 걸러짐: A not human / 우리 동적 2.7 세 점으로 정적 불가 → 동적 동작 필요 (L_shoulder_abd, t=2.7)
- s8 #5 오른손 → 새 #n2 (jug, 2.88 m): 걸러짐: A not human / 우리 동적 2.7 세 점으로 정적 불가 → 동적 동작 필요 (L_shoulder_abd, t=2.7)
- s8 #6 왼손 → #112 (jug, 2.73 m): 걸러짐: A not human / 우리 동적 1.93 세 점으로 정적 불가 → 동적 동작 필요 (R_shoulder_flex, t=1.93)
- s8 #7 왼손 → #112 (jug, 2.73 m), 오른손 → #2 (jug, 3.03 m): 걸러짐: A not human / 우리 동적 1.93 세 점으로 정적 불가 → 동적 동작 필요 (R_shoulder_flex, t=1.93) ·
- s9 #0 오른손 → 새 #n1 (jug, 3.32 m): 걸러짐: release: no static balance / 우리 동적  세 점으로 정적 불가 → 동적 동작 필요 (균형 불가, t=inf)
- s9 #1 왼발 → #113 (jug, 2.34 m): 걸러짐: release: not human / 우리 통과 0.97 
- s9 #2 왼손 → 새 #n1 (jug, 3.32 m): 걸러짐: release: no static balance / 우리 동적 1.85 세 점으로 정적 불가 → 동적 동작 필요 (R_shoulder_flex, t=1.85)
- s9 #3 왼손 → #112 (jug, 2.73 m): 걸러짐: release: no static balance / 우리 동적 1.79 세 점으로 정적 불가 → 동적 동작 필요 (R_shoulder_flex, t=1.79)