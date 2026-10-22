-- 돌잡이 ERD v1 (2026-10-17). 표기 snake_case, 시각은 TIMESTAMPTZ.
-- ERD 의 ENUM 타입은 VARCHAR + CHECK 로 둔다 (JPA 매핑이 단순하고 psql 에서 다루기 쉽다).

-- 3-1. 회원
CREATE TABLE users (
    id                    BIGSERIAL PRIMARY KEY,
    google_sub            VARCHAR(64)  NOT NULL UNIQUE,
    email                 VARCHAR(255),
    nickname              VARCHAR(12),
    status                VARCHAR(20)  NOT NULL DEFAULT 'ACTIVE'
                          CHECK (status IN ('ACTIVE', 'WITHDRAW_PENDING', 'DELETED')),
    onboarding_completed  BOOLEAN      NOT NULL DEFAULT FALSE,
    withdraw_requested_at TIMESTAMPTZ,
    created_at            TIMESTAMPTZ  NOT NULL DEFAULT now(),
    updated_at            TIMESTAMPTZ  NOT NULL DEFAULT now()
);
-- 닉네임 중복은 대소문자 무시. DELETED 회원의 닉네임은 중복 대상이 아니다.
CREATE UNIQUE INDEX ux_users_nickname_lower ON users (lower(nickname)) WHERE status <> 'DELETED';

-- 3-2. 동의 이력
CREATE TABLE user_consent (
    id           BIGSERIAL PRIMARY KEY,
    user_id      BIGINT      NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    consent_type VARCHAR(20) NOT NULL CHECK (consent_type IN ('BODY_INFO', 'VIDEO_STORAGE')),
    version      VARCHAR(20) NOT NULL,
    agreed       BOOLEAN     NOT NULL,
    agreed_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX ix_user_consent_latest ON user_consent (user_id, consent_type, agreed_at DESC);

-- 3-3. 신체 프로필 (users 1:1)
CREATE TABLE body_profile (
    user_id            BIGINT       PRIMARY KEY REFERENCES users (id) ON DELETE CASCADE,
    height_cm          NUMERIC(4,1) NOT NULL,
    weight_kg          NUMERIC(4,1) NOT NULL,
    arm_span_cm        NUMERIC(4,1) NOT NULL,
    arm_span_estimated BOOLEAN      NOT NULL,
    grip_strength_kg   NUMERIC(4,1),
    age                SMALLINT,
    gender             VARCHAR(10)  CHECK (gender IN ('MALE', 'FEMALE')),
    tpose_image_key    VARCHAR(255),
    tpose_uploaded_at  TIMESTAMPTZ,
    segment_lengths    JSONB,
    created_at         TIMESTAMPTZ  NOT NULL DEFAULT now(),
    updated_at         TIMESTAMPTZ  NOT NULL DEFAULT now()
);

-- 3-4. 암장 (시드)
CREATE TABLE gym (
    id        BIGSERIAL PRIMARY KEY,
    name      VARCHAR(100) NOT NULL,
    address   VARCHAR(255),
    latitude  NUMERIC(9,6) NOT NULL,
    longitude NUMERIC(9,6) NOT NULL,
    is_active BOOLEAN      NOT NULL DEFAULT TRUE
);

-- 3-5. 암장별 색→V등급 환산표 (시드)
CREATE TABLE gym_color_grade (
    id         BIGSERIAL PRIMARY KEY,
    gym_id     BIGINT      NOT NULL REFERENCES gym (id),
    color_name VARCHAR(30) NOT NULL,
    color_hex  CHAR(7)     NOT NULL,
    v_grade    SMALLINT    NOT NULL CHECK (v_grade BETWEEN 0 AND 15),
    sort_order SMALLINT    NOT NULL,
    UNIQUE (gym_id, color_name)
);

-- 3-6. 문제 (시드)
CREATE TABLE problem (
    id             BIGSERIAL PRIMARY KEY,
    gym_id         BIGINT      NOT NULL REFERENCES gym (id),
    color_grade_id BIGINT      NOT NULL REFERENCES gym_color_grade (id),
    name           VARCHAR(50) NOT NULL,
    wall_section   VARCHAR(50),
    is_active      BOOLEAN     NOT NULL DEFAULT TRUE,
    UNIQUE (gym_id, color_grade_id, name)
);

-- 3-7. 정답지 (problem 1:1, 시드). 행이 없으면 정답지 없는 문제.
CREATE TABLE route_answer (
    problem_id BIGINT      PRIMARY KEY REFERENCES problem (id),
    steps      JSONB       NOT NULL,
    step_count SMALLINT    NOT NULL,
    version    SMALLINT    NOT NULL DEFAULT 1,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 3-8. 시도 (녹화 1건)
CREATE TABLE attempt (
    id             BIGSERIAL PRIMARY KEY,
    user_id        BIGINT       NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    gym_id         BIGINT       NOT NULL REFERENCES gym (id),
    color_grade_id BIGINT       NOT NULL REFERENCES gym_color_grade (id),
    problem_id     BIGINT       REFERENCES problem (id),
    mode           VARCHAR(10)  NOT NULL CHECK (mode IN ('ROUTE', 'POSE')),
    source         VARCHAR(10)  NOT NULL CHECK (source IN ('APP', 'UPLOAD')),
    result         VARCHAR(10)  NOT NULL CHECK (result IN ('TOPPED', 'FAILED')),
    recorded_at    TIMESTAMPTZ  NOT NULL,
    duration_sec   NUMERIC(7,2) NOT NULL,
    topped_at_sec  NUMERIC(7,2),
    marker_at_sec  NUMERIC(7,2),
    marker_source  VARCHAR(10)  NOT NULL DEFAULT 'NONE' CHECK (marker_source IN ('AUTO', 'MANUAL', 'NONE')),
    created_at     TIMESTAMPTZ  NOT NULL DEFAULT now()
);
CREATE INDEX ix_attempt_user_recorded     ON attempt (user_id, recorded_at DESC);
CREATE INDEX ix_attempt_user_gym_recorded ON attempt (user_id, gym_id, recorded_at DESC);
CREATE INDEX ix_attempt_leaderboard       ON attempt (result, source, recorded_at);

-- 3-9. 영상 (attempt 1:1)
CREATE TABLE video (
    id           BIGSERIAL PRIMARY KEY,
    attempt_id   BIGINT       NOT NULL UNIQUE REFERENCES attempt (id) ON DELETE CASCADE,
    user_id      BIGINT       NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    s3_key       VARCHAR(512) NOT NULL UNIQUE,
    content_type VARCHAR(50)  NOT NULL,
    size_bytes   BIGINT,
    duration_sec NUMERIC(7,2),
    status       VARCHAR(10)  NOT NULL DEFAULT 'PENDING' CHECK (status IN ('PENDING', 'UPLOADED', 'DELETED')),
    watermarked  BOOLEAN      NOT NULL DEFAULT FALSE,
    uploaded_at  TIMESTAMPTZ,
    deleted_at   TIMESTAMPTZ
);

-- 3-10. 분석 요청
CREATE TABLE analysis_request (
    id               BIGSERIAL PRIMARY KEY,
    attempt_id       BIGINT       NOT NULL REFERENCES attempt (id) ON DELETE CASCADE,
    user_id          BIGINT       NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    request_uuid     UUID         NOT NULL UNIQUE,
    status           VARCHAR(12)  NOT NULL
                     CHECK (status IN ('REQUESTED', 'PROCESSING', 'COMPLETED', 'FAILED', 'TIMEOUT')),
    window_start_sec NUMERIC(7,2) NOT NULL,
    window_end_sec   NUMERIC(7,2) NOT NULL,
    pose_input       JSONB,
    hold_map         JSONB,
    error_code       VARCHAR(50),
    requested_at     TIMESTAMPTZ  NOT NULL DEFAULT now(),
    completed_at     TIMESTAMPTZ
);
CREATE INDEX ix_analysis_request_attempt ON analysis_request (attempt_id, requested_at DESC);
CREATE INDEX ix_analysis_request_status  ON analysis_request (status, requested_at);

-- 3-11. 분석 결과 (analysis_request 1:1)
CREATE TABLE analysis_result (
    analysis_request_id BIGINT       PRIMARY KEY REFERENCES analysis_request (id) ON DELETE CASCADE,
    stuck_at_sec        NUMERIC(7,2) NOT NULL,
    causes              JSONB        NOT NULL,
    recommended_pose    JSONB        NOT NULL,
    reach_range         JSONB,
    summary             VARCHAR(200) NOT NULL,
    raw_response        JSONB        NOT NULL,
    created_at          TIMESTAMPTZ  NOT NULL DEFAULT now()
);
