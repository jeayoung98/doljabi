# 1·2번 합치기: 관절 한도 파일 옵션 — 상태: 코드 들어감, 1번 파일 대기
- 옵션: `--limits <joint_limits.json>` (score.py, request.py; 환경변수 SIM2_LIMITS). 없으면 기존 고정 표. 형식 {관절: {tmax_pos, tmax_neg}}: 관절 이름은 `L_hip_flex`(좌우 따로) 또는 `hip_flex`(양쪽 같이), 파일에 없는 관절은 표 값. tmax_pos = 위쪽 관절 한계 쪽 힘, tmax_neg = 아래쪽. `curve`·`range_deg`는 아직 안 씀(알려 주세요).
- 가짜 한도 파일로 효과 확인(고관절 굽힘 pos만 0.5배 → 그 관절만 반으로, 나머지 그대로). 기본값 점검(test_inputs·test_request) ok.
- 판정 변화표(real_start·점검 세트 on/off)는 sim1_myo/results/joint_limits.json 이 오면 돌려서 채움.
