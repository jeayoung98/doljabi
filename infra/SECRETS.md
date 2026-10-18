# 환경변수·시크릿 목록

돌잡이에서 쓰는 비밀 값과 설정 값의 **이름**, 쓰는 곳, 보관 위치를 모아둔 문서예요.
**실제 값은 이 문서에도, 레포 어디에도 적지 않아요.** ([CLAUDE.md](../CLAUDE.md) §7)

> 이름은 인프라가 정한 **제안**이에요. BE(주하 님)·앱(지원 님)과 합의하면 "합의" 칸을 채워요.

## 보관 위치 세 곳

| 위치 | 무엇 | 누가 넣나 |
|---|---|---|
| 서버 `.env` | 메인 서버 docker compose 가 읽는 값. 이름 목록은 [server/.env.example](server/.env.example) | 인프라 |
| Jenkins Credentials | 빌드·배포 때 Jenkins 가 쓰는 값. Jenkins 화면에서 등록하고 Jenkins 가 암호화해서 보관 | 인프라 |
| 각자 PC | 로컬 개발용 값. DB는 `infra/local/.env`, 앱은 `android/local.properties` | 각자 |

비밀번호처럼 사람이 만드는 랜덤 값은 Git Bash 에서 `openssl rand -hex 32` 로 만들어요.

## 1. 메인 서버 `.env`

| 이름 | 쓰는 곳 | 비밀 | 값 | 필요한 때 | 합의 |
|---|---|---|---|---|---|
| `POSTGRES_DB` | postgres 컨테이너, BE | 아님 | `doljabi` | 3단계 DB | BE |
| `POSTGRES_USER` | postgres 컨테이너, BE | 아님 | `doljabi` | 3단계 DB | BE |
| `POSTGRES_PASSWORD` | postgres 컨테이너, BE | **비밀** | 인프라가 랜덤 생성 | 3단계 DB | BE |
| `REDIS_PASSWORD` | redis 컨테이너, BE | **비밀** | 인프라가 랜덤 생성 | 3단계 DB | BE |
| `SPRING_PROFILES_ACTIVE` | BE | 아님 | `dev` | 5단계 BE 배포 | BE |
| `GOOGLE_WEB_CLIENT_ID` | BE (Google 로그인 토큰 검증). 앱도 같은 값을 씀 | 아님 | Google Cloud 의 Web 클라이언트 ID | 0-4 OAuth 등록 후 | BE·앱 |
| `AI_SERVER_URL` | BE (AI 서버 호출) | 아님 | `http://<AI 서버 IP>:8000` | 6단계 AI 서버 | BE |
| `JWT_SECRET` | BE (토큰 서명) | **비밀** | 인프라가 랜덤 생성 | 로그인을 JWT로 정하면 | BE |
| `AWS_REGION`, `S3_BUCKET`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | BE (영상 업로드) | 키 두 개는 **비밀** | AWS 콘솔 | S3 승인 후 | BE |

- BE 는 서버에서 컨테이너 이름으로 접속해요: PostgreSQL `postgres:5432`, Redis `redis:6379`. 로컬에서는 `localhost`.
- DB 이름·계정·비밀번호 변수 이름은 로컬(`infra/local/.env.example`)과 서버가 같아요. BE 설정 파일 하나로 두 곳을 다 읽게 하려는 거예요.

## 2. Jenkins Credentials

| ID | 종류 | 무엇 | Jenkinsfile 안 이름 | 필요한 때 |
|---|---|---|---|---|
| `gitlab-token` | GitLab API token | GitLab 레포 읽기·웹훅 연결용 토큰 | - | 2단계 Jenkins |
| `android-keystore` | Secret file | release keystore 파일(`.jks`) | `KEYSTORE_PATH` | 2단계 APK 빌드 |
| `android-keystore-password` | Secret text | keystore 비밀번호 | `KEYSTORE_PASSWORD` | 2단계 APK 빌드 |
| `android-key-alias` | Secret text | 키 별칭 | `KEY_ALIAS` | 2단계 APK 빌드 |
| `android-key-password` | Secret text | 키 비밀번호 | `KEY_PASSWORD` | 2단계 APK 빌드 |
| `mm-webhook-url` | Secret text | MM 알림 웹훅 주소 (주소만 알면 누구나 글을 올릴 수 있음) | `MM_WEBHOOK_URL` | 2단계 알림 |
| `backend-env` | Secret file | 메인 서버 `.env` 파일 전체 | - | 7단계 BE 자동 배포 |
| `ai-server-ssh` | SSH Username with private key | AI 서버 접속 키 | - | 7단계 AI 자동 배포 |

Jenkins 관리자 계정 비밀번호는 Credentials 가 아니라 아래 "정할 것"의 보관 방법으로 관리해요.

## 3. 앱 서명

| 이름 | 로컬 (`android/local.properties`) | Jenkins | 합의 |
|---|---|---|---|
| `KEYSTORE_PATH` | 각자 PC 의 keystore 파일 경로 | `android-keystore` 파일 경로 | 앱 |
| `KEYSTORE_PASSWORD` | keystore 비밀번호 | `android-keystore-password` | 앱 |
| `KEY_ALIAS` | 키 별칭 | `android-key-alias` | 앱 |
| `KEY_PASSWORD` | 키 비밀번호 | `android-key-password` | 앱 |

- 앱 `build.gradle` 은 로컬에서는 `local.properties`, Jenkins 에서는 환경변수에서 **같은 이름**으로 읽어요. (가이드 0-4)
- keystore 는 두 개예요: 배포용 release keystore, 팀 공용 debug keystore. 둘 다 레포 밖에 두고 백업해요.
  release keystore 를 잃어버리면 같은 앱으로 업데이트를 못 해요.

## 4. AI 서버

지금은 없어요. 모델 가중치를 Hugging Face 에서 받게 되면 `HF_TOKEN` 을 AI 서버 `.env` 에 추가해요.

## 정할 것

- **비밀 값 전달·보관 방법.** MM·노션·Jira 에 붙여넣지 않아요(CLAUDE.md §7). 팀이 쓸 방법을 정해야 해요.
- **변수 이름 합의.** §1 은 BE(주하 님), §3 은 앱(지원 님)과 맞춰요.
