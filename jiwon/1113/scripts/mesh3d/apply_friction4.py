"""4번 벽 시뮬 파일(final_wall4/sim_export)에 마찰 계수 표와 계산 방식을 넣는다 (2026-11-12 사용자와 정한 구조).
  마찰 계수 = 재질이 가진 값. 손인지 발인지 × 정지인지 미끄러지는 중인지, 숫자 4개. 기울기·면적은 계수에 넣지 않고 따로 엮는다.
    - 기울기: 누르는 방향과 면의 수직 방향 사이 각 θ → 필요한 마찰 tan θ. tan θ ≤ μ 이면 버팀, 여유 = 1 - tan θ / μ
    - 면적:  손·발이 그 면에 다 올라가는지 → min(1, 면 넓이 / 기준 넓이)
  홀드·볼륨·벽을 따로 잰 자료가 없어서 값은 나누지 않는다. 대신 메시마다 surface(hold / volume / wall) 표시만 붙여 둔다 (값이 생기면 by_surface 에 넣으면 됨).
  홀드 표면 질감은 나중에 홀드별 friction_scale(없으면 1.0)로 확장.
넣는 것: wall.friction, wall.contact_model, 빨강 문제 홀드의 surface
사용: python scripts/mesh3d/apply_friction4.py     (순서: export_wall4 → apply_grips4 → push_faces → apply_friction4 → zip_wall4)
"""
import glob, json
D = "out/mesh3d/bkred_1102/final_wall4_v3/sim_export/"      # 11/13: v3 (문제 4개). final_wall4/, final_wall4_v2/ 는 주하에게 준 것이라 건드리지 않음
FRICTION = dict(
    foot=dict(static=1.06, kinetic=0.90),
    hand=dict(static=0.70, kinetic=0.60),
    by_surface=None,       # 홀드·볼륨·벽을 따로 잰 값이 생기면 {"hold": {...}, "volume": {...}, "wall": {...}} 로. 지금은 모든 면에 위 값
    basis=dict(
        foot="Elkington 외 2024 (Sports Engineering 27:30) 표 6. 클라이밍화 고무 5종 × 화강암, 누르는 힘 30N·60N. 정지 0.97~1.21 평균 1.06, 미끄러지는 중 0.76~1.14 평균 0.90. 인공 홀드 위에서 잰 값은 아님",
        hand_static="Fuss 외 2020 (Front. Psychol.). 표면 14종 × 22명, 등반 중 실제로 쓴 값 0.53~0.84 의 가운데. 미끄러지기 직전 한계값이 아니라 낮을 수 있음. 초크 변수는 따로 두지 않음",
        hand_kinetic="근거 없음. 고무의 정지 대 미끄러지는 중 비율(0.85)을 손에 그대로 적용한 가정"),
    note="임시값. 초크·습도·온도·고무 종류·누르는 힘의 크기는 변수에서 뺌. 홀드별 질감(friction_scale)은 나중에 추가")
MODEL = dict(
    slope="누르는 힘의 방향 F 와 면의 push_dir 사이 각을 θ 라 하면 필요한 마찰 = tan θ. tan θ ≤ μ 이면 안 미끄러짐. 여유(0~1) = 1 - tan θ / μ",
    slope_down="똑바로 아래(중력 방향)로 누르는 경우의 tan θ 는 push_faces[].need_friction_down 에 미리 들어 있음",
    area="면적 요인(0~1) = min(1, 면의 area_cm2 / 기준 넓이). 손·발이 그 면에 다 올라가는지",
    foot_area_ref_cm2=15, hand_area_ref_cm2=60,
    area_basis="발 15cm²: Elkington 외 2024 의 어림(75kg 등반가의 신발 접촉 넓이 10~20cm²)의 가운데. 손 60cm²: 근거 없는 가정(손바닥)",
    pull="당기는 힘은 마찰이 아니라 grips / grip_dirs (입구 깊이별 계수)")
SURFACE = dict(H130="volume", H132="volume", H032="volume")      # hold_id 로 적음 (이름 source_id 는 11/13 에 바뀜): H130·H132 = 아래쪽 큰 빨강 볼륨 둘(이름 99·160), H032 = K2      # K2 = 가운데 위 큰 검정 삼각 볼륨 (검정 A·빨강·파랑에 같이 듦)      # 빨강 문제 홀드 가운데 각진 큰 볼륨. 나머지 빨강은 홀드 (크기로 자동 분류된 is_volume 은 R2·R3·R7 을 볼륨으로 잘못 봄)

for f in [D + "holds_wall_cm.json"] + sorted(glob.glob(D + "problems/*.json")):
    J = json.load(open(f, encoding="utf-8")); J["wall"]["friction"] = FRICTION; J["wall"]["contact_model"] = MODEL; J["wall"]["surface"] = "wall"; n = 0
    for h in J["holds"]:
        h.pop("surface", None)
        if h.get("problem_ids"): h["surface"] = SURFACE.get(h["hold_id"], "hold"); n += 1
    json.dump(J, open(f, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("마찰 표 넣음: 발 %s, 손 %s · surface 표시 %d개 (볼륨 %s)" % (FRICTION["foot"], FRICTION["hand"], n, sorted(SURFACE)))
