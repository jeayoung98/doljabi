-- 로컬·dev 서버용 샘플 데이터 (spring.flyway.locations 에 db/seed 가 있을 때만 적재). 실제 암장·정답지는 DATA 파트가 준다.
-- 반복 마이그레이션(R__): 버전이 없어 뒤에 V2, V3 가 와도 Flyway 검증에 안 걸리고, 이 파일을 고치면 다시 실행된다.
-- 그래서 모든 INSERT 는 재실행해도 안전해야 한다 (ON CONFLICT DO NOTHING).
INSERT INTO gym (id, name, address, latitude, longitude) VALUES
    (1, '더클라임 강남', '서울 강남구 테헤란로 ...', 37.500812, 127.036590),
    (2, '더클라임 신림', '서울 관악구 신림로 ...', 37.484500, 126.929500)
ON CONFLICT (id) DO NOTHING;
SELECT setval('gym_id_seq', (SELECT MAX(id) FROM gym));

INSERT INTO gym_color_grade (id, gym_id, color_name, color_hex, v_grade, sort_order) VALUES
    (1, 1, '노랑', '#FDD835', 0, 1),
    (2, 1, '주황', '#FB8C00', 1, 2),
    (3, 1, '초록', '#43A047', 2, 3),
    (4, 1, '파랑', '#1E88E5', 3, 4),
    (5, 1, '빨강', '#E53935', 4, 5),
    (6, 2, '노랑', '#FDD835', 0, 1),
    (7, 2, '빨강', '#E53935', 3, 2)
ON CONFLICT (id) DO NOTHING;
SELECT setval('gym_color_grade_id_seq', (SELECT MAX(id) FROM gym_color_grade));

INSERT INTO problem (id, gym_id, color_grade_id, name, wall_section) VALUES
    (1, 1, 5, 'A벽 3번', 'A벽'),
    (2, 1, 5, 'B벽 1번', 'B벽'),
    (3, 1, 4, 'A벽 1번', 'A벽')
ON CONFLICT (id) DO NOTHING;
SELECT setval('problem_id_seq', (SELECT MAX(id) FROM problem));

INSERT INTO route_answer (problem_id, steps, step_count, version) VALUES
    (1, '[{"order":1,"limb":"LEFT_HAND","hold":{"x":0.31,"y":0.92},"direction":"11시","note":"스타트"},{"order":2,"limb":"RIGHT_HAND","hold":{"x":0.45,"y":0.80},"direction":"1시","note":null}]', 2, 1)
ON CONFLICT (problem_id) DO NOTHING;
