# 재영님 70개 (실제 12 + 후보 58), 벽 1102-01-P2 (빨강), 재영 체형 — 서버 실행 결과

① 실제 12개: 통과 9 · 채점 안 함 1 · 실패 1 · 동적 1 | 가능(통과·경계·동적) 10/12 = 83% · 통과만 9/12 = 75%
② 후보 58개: 통과 38 · 동적 10 · 실패 6 · 경계 3 · 미실행 1
③ 우리 판정 vs 재영님 coarse_pass: 23/57 일치 (거름 통과인데 우리 불가 0, 걸러졌는데 우리 가능 34)
(공중 발을 '벽 위 자리 추정'으로 바꿔 돌린 12개: 통과 3 · 실패 2 | 가능(통과·경계·동적) 3/5 = 60% · 통과만 3/5 = 60%)

## 실제 동작 12개 (성공한 동작)
| 번호 | 움직인 팔다리 | 판정 | 부하 | 이유 | 시작 자세 |
|---|---|---|---|---|---|
| real_01 | lh | 통과 | 0.83 |  | 풀림 |
| real_02 | rh | 통과 | 0.96 |  | 풀림 |
| real_03 | lf+rf | 통과 | 0.8 |  | 풀림 |
| real_04 | lh | 통과 | 0.83 |  | 풀림 |
| real_05 | lf | 채점 안 함 | - | 현재 자세를 풀지 못해 채점하지 않음 | 못 풂 |
| real_06 | rh | 통과 | 0.67 |  | 풀림 |
| real_07 | lh+lf | 실패 | - | 손발 이탈 2 cm · 순서 2가지를 시도한 것 중 가장 나은 결과 | 풀림 |
| real_08 | lf | 통과 | 0.63 |  | 풀림 |
| real_09 | rh | 동적 | 1.26 | 세 점으로 정적 불가 → 동적 동작 필요 (R_hip_flex, t=1.26) | 풀림 |
| real_10 | lf | 통과 | 0.51 |  | 풀림 |
| real_11 | lh | 통과 | 0.73 |  | 풀림 |
| real_12 | rh | 통과 | 0.53 |  | 풀림 |
| realg_03 | lf+rf | 통과 | 0.83 |  | 풀림 |
| realg_04 | lh | 통과 | 0.8 |  | 풀림 |
| realg_05 | lf | 실패 | - | 닿지 않음 (8 cm 모자람, 나머지 세 점 고정) | 풀림 |
| realg_07 | lh+lf | 실패 | - | 몸을 끝까지 뻗어도 손발을 동시에 못 잡음 (잡은 손발이 1.6 cm 밀림) · 순서 2가지를 시도한 것 중 | 풀림 |
| realg_08 | lf | 통과 | 0.63 |  | 풀림 |

## 재영님 거름과 다른 후보
- s1 #3 왼손 → #106 (jug, 1.99 m), 오른손 → #110 (jug, 1.76 m): 걸러짐: A not human / 우리 통과 0.86 
- s1 #4 왼손 → #113 (jug, 2.34 m), 오른발 → 허공: 걸러짐: A not human / 우리 통과 0.73 
- s2 #2 오른발 → #99 (volume, 1.05 m): 걸러짐: release: unreachable / 우리 통과 0.7 
- s2 #3 오른발 → #99 (volume, 1.05 m): 걸러짐: release: unreachable / 우리 통과 0.7 
- s2 #5 왼손 → #113 (jug, 2.34 m): 걸러짐: transit: not human / 우리 통과 0.68 
- s2 #6 오른발 → #99 (volume, 1.05 m): 걸러짐: release: unreachable / 우리 통과 0.7 
- s3 #3 왼손 → #113 (jug, 2.34 m): 걸러짐: A not human / 우리 통과 0.95 
- s3 #4 오른손 → #113 (jug, 2.34 m), 오른발 → 허공: 걸러짐: A not human / 우리 통과 0.89 
- s4 #0 오른손 → #112 (jug, 2.73 m): 걸러짐: release: unreachable / 우리 동적 1.32 세 점으로 정적 불가 → 동적 동작 필요 (R_hip_abd, t=1.32)
- s4 #1 오른손 → #109 (jug, 2.73 m): 걸러짐: release: not human / 우리 동적 1.32 세 점으로 정적 불가 → 동적 동작 필요 (L_elbow, t=1.32)
- s4 #2 왼손 → #109 (jug, 2.73 m): 걸러짐: release: no static balance / 우리 경계 1.08 한계 8% 초과 (R_hip_abd) · 한계값 오차 범위 안
- s4 #4 왼손 → #113 (jug, 2.34 m): 걸러짐: release: no static balance / 우리 경계 1.1 한계 10% 초과 (R_hip_abd) · 한계값 오차 범위 안
- s5 #2 오른발 → #110 (jug, 1.76 m): 걸러짐: transit: not human / 우리 통과 0.54 
- s5 #4 오른손 → #112 (jug, 2.73 m): 걸러짐: release: no static balance / 우리 통과 0.59 
- s5 #5 오른손 → #109 (jug, 2.73 m): 걸러짐: release: torque over limit / 우리 통과 0.62 
- s6 #2 왼손 → 새 #n1 (jug, 3.32 m): 걸러짐: release: no static balance / 우리 동적 2.21 세 점으로 정적 불가 → 동적 동작 필요 (R_shoulder_abd, t=2.21)
- s6 #4 왼손 → #112 (jug, 2.73 m), 왼발 → #116 (jug, 1.46 m): 걸러짐: release: no static balance / 우리 통과 0.77 
- s6 #5 왼발 → #110 (jug, 1.76 m), 오른발 → #110 (jug, 1.76 m): 걸러짐: release: no static balance / 우리 통과 0.72 
- s6 #6 왼발 → #106 (jug, 1.99 m), 오른발 → #106 (jug, 1.99 m): 걸러짐: release: no static balance / 우리 통과 0.75 
- s6 #7 오른손 → #2 (jug, 3.03 m): 걸러짐: release: no static balance / 우리 동적  세 점으로 정적 불가 → 동적 동작 필요 (균형 불가, t=inf)
- s6 #8 오른손 → 새 #n2 (jug, 2.88 m): 걸러짐: release: no static balance / 우리 동적  세 점으로 정적 불가 → 동적 동작 필요 (균형 불가, t=inf)
- s7 #0 왼손 → 새 #n1 (jug, 3.32 m): 걸러짐: release: no static balance / 우리 통과 0.59 
- s7 #3 오른손 → #2 (jug, 3.03 m): 걸러짐: release: unreachable / 우리 통과 0.9 
- s7 #4 오른손 → 새 #n2 (jug, 2.88 m): 걸러짐: release: unreachable / 우리 통과 0.9 
- s7 #5 왼손 → #112 (jug, 2.73 m): 걸러짐: release: unreachable / 우리 통과 0.6 
- s8 #0 왼손 → 새 #n1 (jug, 3.32 m): 걸러짐: A not human / 우리 통과 0.75 
- s8 #1 오른손 → 새 #n1 (jug, 3.32 m): 걸러짐: A not human / 우리 동적 1.58 세 점으로 정적 불가 → 동적 동작 필요 (L_shoulder_abd, t=1.58)
- s8 #2 왼발 → #113 (jug, 2.34 m): 걸러짐: A not human / 우리 통과 0.66 
- s8 #4 오른손 → #2 (jug, 3.03 m): 걸러짐: A not human / 우리 동적 1.5 세 점으로 정적 불가 → 동적 동작 필요 (waist_flex, t=1.5)
- s8 #5 오른손 → 새 #n2 (jug, 2.88 m): 걸러짐: A not human / 우리 동적 1.5 세 점으로 정적 불가 → 동적 동작 필요 (waist_flex, t=1.5)
- s8 #6 왼손 → #112 (jug, 2.73 m): 걸러짐: A not human / 우리 통과 0.76 
- s8 #7 왼손 → #112 (jug, 2.73 m), 오른손 → #2 (jug, 3.03 m): 걸러짐: A not human / 우리 통과 0.98 
- s9 #0 오른손 → 새 #n1 (jug, 3.32 m): 걸러짐: release: no static balance / 우리 동적 2.15 세 점으로 정적 불가 → 동적 동작 필요 (L_shoulder_abd, t=2.15)
- s9 #1 왼발 → #113 (jug, 2.34 m): 걸러짐: release: not human / 우리 통과 0.77 