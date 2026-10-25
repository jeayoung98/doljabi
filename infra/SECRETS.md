# 환경변수·시크릿 목록

돌잡이에서 쓰는 비밀 값과 설정 값의 **이름**, 쓰는 곳, 보관 위치를 모아둔 문서예요.
**실제 값은 이 문서에도, 레포 어디에도 적지 않아요.** ([CLAUDE.md](../CLAUDE.md) §7)

> 이름은 10/19 요청사항에서 BE(주하 님)·앱(지원 님)과 확정했어요. 바꿀 때는 이 문서와 해당 파트에 같이 알려요.

## 보관 위치 세 곳

| 위치 | 무엇 | 누가 넣나 |
|---|---|---|
| 서버 `.env` | 메인 서버 docker compose 와 BE 컨테이너가 읽는 값. 이름 목록은 [server/.env.example](server/.env.example) | 인프라 |
| Jenkins Credentials | 빌드·배포 때 Jenkins 가 쓰는 값. Jenkins 화면에서 등록하고 Jenkins 가 암호화해서 보관 | 인프라 |
| 각자 PC | 로컬 개발용 값. DB는 `infra/local/.env`, 앱은 `android/local.properties` | 각자 |

비밀번호처럼 사람이 만드는 랜덤 값은 Git Bash 에서 `openssl rand -hex 32` 로 만들어요.

## 1. 메인 서버 `.env`

| 이름 | 쓰는 곳 | 비밀 | 값 | 필요한 때 |
|---|---|---|---|---|
| `POSTGRES_DB` | postgres 컨테이너, BE | 아님 | `doljabi` | 3단계 DB |
| `POSTGRES_USER` | BE, postgres 컨테이너(앱 계정 만들 때) | 아님 | `doljabi` (앱 계정: DB 주인, 슈퍼유저 아님) | 3단계 DB |
| `POSTGRES_PASSWORD` | BE, postgres 컨테이너(앱 계정 만들 때) | **비밀** | 인프라가 랜덤 생성 | 3단계 DB |
| `POSTGRES_ADMIN_PASSWORD` | postgres 컨테이너만 (관리자 `postgres`). BE 에는 안 넘김 | **비밀** | 인프라가 랜덤 생성 | 3단계 DB |
| `POSTGRES_HOST` | BE | 아님 | `postgres` (컨테이너 이름) | 5단계 BE 배포 |
| `REDIS_PASSWORD` | redis 컨테이너, BE | **비밀** | 인프라가 랜덤 생성 | 3단계 DB |
| `REDIS_HOST` | BE | 아님 | `redis` (컨테이너 이름) | 5단계 BE 배포 |
| `SPRING_PROFILES_ACTIVE` | BE | 아님 | 서버 `dev` (로컬은 `local`) | 5단계 BE 배포 |
| `GOOGLE_WEB_CLIENT_ID` | BE (Google 로그인 토큰의 aud 검증). 앱의 `serverClientId` 와 같은 값 | 아님 | Google Cloud 의 Web 클라이언트 ID | 0-4 OAuth 등록 후 |
| `AI_SERVER_URL` | BE (AI 서버 호출) | 아님 | `http://<AI 서버 IP>:8000` | 6단계 AI 서버 |
| `SPRING_FLYWAY_LOCATIONS` | BE (Flyway, 샘플 암장 데이터) | 아님 | dev 서버만 `classpath:db/migration,classpath:db/seed`. prod 는 안 넣음. 한 번 넣으면 빼지 않음 | 5단계 BE 배포 |
| `DOLJABI_STORAGE_STUB` | BE (영상·T자 사진 저장소) | 아님 | dev 서버에 `true` (S3 승인 전까지 가짜 저장소). 승인되면 이 줄을 지우고 S3 값을 넣음 | 5단계 BE 배포 |
| `AWS_REGION`, `S3_BUCKET`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `S3_ENDPOINT` | BE (영상 업로드) | 키 두 개는 **비밀** | AWS 콘솔 | 영상 저장 방식이 S3 로 정해지면 |

- BE 는 `application.yml` 에서 `${POSTGRES_USER}` 처럼 이름을 직접 적어서 읽어요. 이름을 안 적어도 Spring 이 설정 이름으로 바꿔 읽는 건 `SPRING_PROFILES_ACTIVE`, `SPRING_FLYWAY_LOCATIONS`(`spring.flyway.locations`), `DOLJABI_STORAGE_STUB`(`doljabi.storage.stub`)이에요.
- `SPRING_FLYWAY_LOCATIONS`·`DOLJABI_STORAGE_STUB` 는 dev 서버 전용이에요 (10/19 BE 요청, S15P31A203-188). BE 코드는 바꾸지 않아요.
- 서버에서 BE 는 `POSTGRES_HOST`·`REDIS_HOST`(컨테이너 이름)로 붙어요. 로컬에서는 이 둘을 안 넣어서 BE 기본값 `localhost` 를 써요. 포트는 5432·6379 고정이라 변수가 없어요.
- DB 이름·계정·비밀번호 변수 이름은 로컬(`infra/local/.env.example`)과 서버가 같아요. BE 설정 파일 하나로 두 곳을 다 읽게 하려는 거예요.
- 서버 PostgreSQL 은 관리자(`postgres`)와 앱 계정(`POSTGRES_USER`)을 나눠요 (S15P31A203-71). BE 가 뚫려도 관리자 권한(계정 만들기, 서버 명령 실행 등)은 안 넘어가게요. 관리자 비밀번호는 compose 에서 BE 쪽 값을 비워서 BE 컨테이너에 안 들어가요. 관리할 때는 서버 안에서 `docker compose exec postgres psql -U postgres` 로 비밀번호 없이 들어가요. 로컬(`infra/local`)은 계정 하나 그대로예요.
- 로그인은 JWT 를 쓰지 않아요 (팀 결정). 그래서 토큰 서명용 비밀키는 없어요.
- 영상 저장은 S3 승인 여부에 따라 달라요. S3 가 안 되면 EC2 디스크 + Nginx 로 가고, 변수는 저장 경로 하나로 바뀌어요.
- `S3_ENDPOINT` 는 AWS S3 면 비워요. MinIO 같은 S3 호환 저장소를 쓸 때만 주소를 넣어요 (BE `application.yml` 의 `doljabi.storage.endpoint`, 10/19 -85).

## 2. Jenkins Credentials

| ID | 종류 | 무엇 | Jenkinsfile 안 이름 | 필요한 때 |
|---|---|---|---|---|
| `gitlab-token` | Username with password | GitLab 배포 토큰(Deploy token, `read_repository`)의 사용자 이름과 토큰. Jenkins 가 Git 으로 코드를 받을 때 써요 | - | 2단계 Jenkins |
| `android-keystore` | Secret file | release keystore 파일(`.jks`) | `KEYSTORE_PATH` | 2단계 APK 빌드 |
| `android-keystore-password` | Secret text | keystore 비밀번호 | `KEYSTORE_PASSWORD` | 2단계 APK 빌드 |
| `android-key-alias` | Secret text | 키 별칭 | `KEY_ALIAS` | 2단계 APK 빌드 |
| `android-key-password` | Secret text | 키 비밀번호 | `KEY_PASSWORD` | 2단계 APK 빌드 |
| `android-debug-keystore` | Secret file | 팀 공용 debug keystore 파일. develop 머지 때 만드는 dev 앱(`devDebug`) 서명용. 별칭·비밀번호는 안드로이드 기본값이라 따로 없음 | `DEBUG_KEYSTORE_PATH` | dev 앱 빌드 (S15P31A203-195) |
| `mm-webhook-url` | Secret text | MM 알림 웹훅 주소 (주소만 알면 누구나 글을 올릴 수 있음) | `MM_WEBHOOK_URL` | 2단계 알림 |
| `ai-server-ssh` | SSH Username with private key | AI 서버 접속 키 | - | 7단계 AI 자동 배포 |

Jenkins 관리자 계정 비밀번호는 Credentials 가 아니라 아래 "정할 것"의 보관 방법으로 관리해요.

- `gitlab-token` 은 GitLab 레포 Settings → Repository → Deploy tokens 에서 `read_repository` 만 체크해 만든 **배포 토큰**이에요 (Maintainer 권한 필요). 사람 계정과 안 묶이고 이 레포 읽기만 돼요.
  처음엔 종류를 "GitLab API token"으로 적었는데, 그 종류는 Git 으로 코드를 받을 때 쓸 수 없어서 "Username with password"로 고쳤어요 (10/22).
  같은 배포 토큰으로 서버에 레포를 clone 해요. `git clone` 이 물어볼 때 입력하고 서버에는 저장하지 않아요 (`git pull` 때마다 다시 입력).

- BE 자동 배포는 서버 `.env` 를 Credentials 에 복사하지 않아요. 서버 레포 폴더를 Jenkins 에 읽기 전용으로 연결해 서버 `.env` 를 그대로 써요. 원본이 하나라 값이 어긋날 일이 없어요 (S15P31A203-187, `infra/server/BACKEND.md`).
- GitLab 웹훅 비밀 토큰은 Jenkins 작업(`backend-deploy`) 설정에서 만들고 GitLab 웹훅 설정에 같은 값을 넣어요. Credentials 에 따로 등록하지 않고, 레포·문서·메신저에 적지 않아요.

## 3. 앱 서명

| 이름 | 로컬 (`android/local.properties`) | Jenkins |
|---|---|---|
| `KEYSTORE_PATH` | 각자 PC 의 keystore 파일 경로 | `android-keystore` 파일 경로 |
| `KEYSTORE_PASSWORD` | keystore 비밀번호 | `android-keystore-password` |
| `KEY_ALIAS` | 키 별칭 | `android-key-alias` |
| `KEY_PASSWORD` | 키 비밀번호 | `android-key-password` |
| `DEBUG_KEYSTORE_PATH` | 각자 PC 의 팀 공용 debug keystore 파일 경로 | `android-debug-keystore` 파일 경로 (dev 앱 빌드) |

- 앱 `build.gradle` 은 로컬에서는 `local.properties`, Jenkins 에서는 환경변수에서 **같은 이름**으로 읽어요. (가이드 0-4, 앱 쪽은 `android/README.md` 서명 절)
- keystore 는 두 개예요: 배포용 release keystore, 팀 공용 debug keystore. 둘 다 레포 밖에 두고 백업해요.
  release keystore 를 잃어버리면 같은 앱으로 업데이트를 못 해요.
- 공용 debug keystore 의 별칭·비밀번호는 안드로이드 기본값(`androiddebugkey` / `android`)이라 경로(`DEBUG_KEYSTORE_PATH`)만 받아요. 없으면 그 PC 기본 debug 키로 서명돼 Google 로그인이 안 돼요 (S15P31A203-109).
- Google 로그인용 Android 클라이언트(패키지명 + keystore SHA-1)는 이 keystore 와 묶여요. Google Cloud 에 `com.doljabi.app` + debug·release SHA-1 로 2개 등록했어요 (S15P31A203-115, 10/20). 지문은 인프라 세팅 가이드 0-4 표에 있어요.

## 4. AI 서버

지금은 없어요. 모델 가중치를 Hugging Face 에서 받게 되면 `HF_TOKEN` 을 AI 서버 `.env` 에 추가해요.

## 정할 것

- **비밀 값 전달·보관 방법.** MM·노션·Jira 에 붙여넣지 않아요(CLAUDE.md §7). 팀이 쓸 방법을 정해야 해요.
