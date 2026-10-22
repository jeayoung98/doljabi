# backend — 돌잡이 메인 서버

Java 21 · Spring Boot 4.1.1 · PostgreSQL 16 · Redis 8 · Gradle 9.8 (wrapper)
담당 윤주하. 브랜치 `backend/<type>/S15P31A203-N-desc` → `backend/dev` → `backend/jenkins`(배포).

## 1. 실행하기

### 준비 (한 번만)

1. **Docker Desktop** 설치 (관리자 권한 필요). DB·Redis 를 컨테이너로 띄운다.
2. JDK 는 따로 안 깔아도 된다. Gradle 이 컴파일용 JDK 21 을 `~/.gradle/jdks` 에 자동으로 받는다.
   Gradle 자체를 실행할 Java 는 필요한데, Android Studio 가 깔려 있으면 그 안의 JDK 를 쓰면 된다:
   ```bash
   export JAVA_HOME="/c/Program Files/Android/Android Studio/jbr"   # Git Bash 기준
   ```

### 매번

```bash
# 1) DB·Redis 켜기 (레포 루트에서)
cd infra/local && cp -n .env.example .env && docker compose up -d && cd ../..

# 2) 서버 켜기 (local 프로필: 샘플 암장 데이터 + dev-login 활성)
cd backend && SPRING_PROFILES_ACTIVE=local ./gradlew bootRun
```

- 헬스체크: http://localhost:8080/api/actuator/health → `{"status":"UP"}`
- Swagger UI: http://localhost:8080/swagger-ui.html
  1. `POST /api/v1/auth/dev-login` 에 `{"googleSub":"test-1","email":"t@t.com"}` → `accessToken` 복사
  2. 오른쪽 위 **Authorize** 에 붙여넣기 → 나머지 API 호출 가능
- 테스트·빌드: `./gradlew test` · `./gradlew build`

설정값은 `src/main/resources/application.yml` 에서 환경변수로 읽는다 (`POSTGRES_*`, `REDIS_*`, `GOOGLE_WEB_CLIENT_ID`, `AI_SERVER_URL`). 이름은 `infra/SECRETS.md` 와 같다. 로컬 기본값이 들어 있어서 아무것도 안 넣어도 `infra/local` 의 DB 에 붙는다.

## 2. 폴더 구조 — 요청이 지나가는 길

```
HTTP 요청
  → SecurityConfig (TokenAuthFilter: Bearer 토큰 → Redis 조회 → AuthUser)
  → OnboardingInterceptor (@OnboardingRequired 면 온보딩 완료 검사)
  → Controller (경로·요청 검증·응답 모양)
  → Service    (업무 규칙, @Transactional)
  → Repository (DB 접근, Spring Data JPA)
  → Entity     (테이블 한 줄 = 객체 하나)
오류는 어디서 던지든 GlobalExceptionHandler 가 받아 공통 형식 { statusCode, message, error:{code} } 로 바꾼다.
```

```
src/main/java/com/doljabi/
├── DoljabiApplication.java   시작점
├── common/                   모든 API 가 같이 쓰는 것
│   ├── ApiResponse           성공 봉투 { statusCode, message, data }
│   ├── ErrorResponse         실패 봉투 { statusCode, message, error:{code} }
│   ├── ErrorCode             명세의 오류 코드 전부 (HTTP 상태 + 메시지)
│   ├── ApiException          서비스에서 throw new ApiException(ErrorCode.X)
│   ├── GlobalExceptionHandler  예외 → 오류 응답
│   ├── PageResponse          페이징 { content, page, size, totalElements, hasNext }
│   └── Times                 Instant → KST(+09:00) 변환
├── config/
│   ├── DoljabiProperties     application.yml 의 doljabi.* (token, google, gym, ai)
│   ├── SecurityConfig        어떤 경로가 토큰 없이 열리는지, 토큰 필터 등록
│   └── WebConfig             인터셉터 등록
├── auth/                     계정 (API 101~103)
│   ├── AuthController        POST /auth/google, /auth/refresh, /auth/logout
│   ├── AuthService           로그인 흐름: Google 검증 → 회원 조회/생성 → 토큰 발급 → Redis 저장
│   ├── GoogleIdTokenVerifier Google ID 토큰 서명·aud 검증 (공개키는 nimbus 가 캐시)
│   ├── TokenService          로그인 토큰(랜덤 문자열) 발급·검증. Access 는 Redis auth:access:{token} (TTL 1h)
│   ├── RefreshTokenStore     Redis auth:refresh:{userId} 에 해시 저장 (TTL 14일)
│   ├── TokenAuthFilter       요청마다 Bearer 토큰을 Redis 에서 찾아 AuthUser 를 SecurityContext 에
│   ├── AuthUser              인증된 사용자 (userId, onboardingCompleted)
│   ├── OnboardingRequired    이 애너테이션이 붙은 컨트롤러는 온보딩 완료자만
│   ├── OnboardingInterceptor 위 애너테이션 검사 → 403 ONBOARDING_REQUIRED
│   └── DevAuthController     local 프로필 전용 POST /auth/dev-login (Google 없이 테스트)
├── user/                     회원 (API 201~204)
│   ├── User, UserStatus, UserConsent, ConsentType   엔티티
│   ├── UserRepository, UserConsentRepository
│   ├── UserService           가입/복구, 온보딩 상태 계산, 닉네임, 동의
│   ├── UserController        GET /users/me, GET /users/nickname/check, PUT /users/me/nickname, POST /users/me/consents
│   └── OnboardingStatus      { nicknameSet, consentDone, bodyProfileDone, completed }
├── bodyprofile/              신체 프로필 (API 301~302)
│   ├── BodyProfile, Gender, BodyProfileRepository
│   ├── BodyProfileService    범위 검증(422 INVALID_BODY_PROFILE), 팔길이 = 키 × 1.0 기본값
│   └── BodyProfileController GET/PUT /users/me/body-profile
└── gym/                      암장·문제·정답지 (API 401~405, 전부 @OnboardingRequired)
    ├── Gym, GymColorGrade, Problem, RouteAnswer + Repository 4개
    ├── GymService            근처 암장(Haversine, 1km), 목록(거리순/이름순), 색, 문제, 정답지
    └── GymController         GET /gyms/nearby, /gyms, /gyms/{id}/colors, /gyms/{id}/problems, /problems/{id}/route-answer

src/main/resources/
├── application.yml           공통 설정 (환경변수 ${이름:기본값})
├── application-local.yml     local 프로필: 샘플 시드 적재, SQL 로그
└── db/
    ├── migration/V1__init.sql    ERD 11개 테이블. Flyway 가 서버 시작 때 자동 실행
    └── seed/V1000__sample_gyms.sql  로컬 샘플 암장 2곳 (local 프로필만)

src/test/java/                DB 없이 도는 단위 테스트 (토큰, 거리 계산)
scripts/commit-gate.sh        커밋 전 자동 실행 (./gradlew test)
```

## 3. 아직 안 한 것

| 항목 | 상태 |
|---|---|
| 시도(501~504)·분석(601~602)·기록(701~703)·리더보드(801) API | 테이블만 있음. 다음 작업 |
| 회원 탈퇴(205), T자 사진(303~304) | 미구현 (S3 필요) |
| S3 연결 | 교보재 승인 후. 지금 `tpose.imageUrl` 은 null |
| 탈퇴 30일 삭제 스케줄러 | 미구현 |
| DB 붙여서 실제 실행 확인 | Docker Desktop 설치 후 |
| Dockerfile · Jenkinsfile | 인프라 소유 (`infra/`) |
