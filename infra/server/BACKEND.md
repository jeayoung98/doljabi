# 운영 BE 컨테이너

메인 서버에서 Spring BE를 PostgreSQL·Redis와 같은 compose 프로젝트(`doljabi-server`)로 실행하기 위한 설정입니다. 서버를 받기 전에 준비한 것이며, 로컬 PC(Docker Desktop)에서만 확인했습니다.

## 구성

| 항목 | 값 |
| --- | --- |
| 이미지 | `backend/Dockerfile` → `doljabi-backend:latest`. JDK 21에서 bootJar를 만들고 JRE 21에서 실행, root가 아닌 `spring` 사용자 |
| 포트 | `127.0.0.1:8080`에만 공개. 외부 요청은 Nginx 443 → `/api/` → 8080 |
| 네트워크 | `doljabi-data`(PostgreSQL·Redis, 내부 전용) + `doljabi-app`(컨테이너 밖으로 나가는 길: AI 서버, Google) |
| 환경 변수 | `infra/server/.env` 전체를 `env_file`로 넘김. BE가 쓰는 변수가 늘어도 compose를 고치지 않아도 됨 |
| 시작 순서 | `postgres`·`redis`가 `healthy`가 된 뒤에 시작 (`depends_on`) |
| 헬스체크 | 컨테이너 안에서 `/api/actuator/health`가 200이면 `healthy` |
| 로그 | json-file, 10MB × 3개 |

`doljabi-data`는 `internal: true`라서 이 네트워크만으로는 인터넷에 나갈 수 없고 포트도 공개할 수 없습니다. 그래서 BE는 일반 네트워크 `doljabi-app`에도 붙습니다. PostgreSQL·Redis는 `doljabi-app`에 붙지 않습니다.

## 필요한 것

1. `infra/server/.env` — [DB.md](DB.md) 절차로 만든 파일에 아래 값도 채웁니다. 변수 목록은 `.env.example`을 따릅니다.
   - `POSTGRES_HOST=postgres`, `REDIS_HOST=redis` (`.env.example` 값 그대로)
   - `SPRING_PROFILES_ACTIVE=dev`
   - `GOOGLE_WEB_CLIENT_ID` — Google Cloud `doljabi` 프로젝트의 웹 클라이언트 ID
   - `AI_SERVER_URL=http://<AI 서버 IP>:8000`
   - dev 서버 전용 두 줄 (10/19 BE 요청, S15P31A203-188). prod 서버에는 넣지 않습니다.
     - `SPRING_FLYWAY_LOCATIONS=classpath:db/migration,classpath:db/seed` — 샘플 암장 데이터(`db/seed/R__sample_gyms.sql`)도 넣습니다. BE 요청대로 한 번 넣으면 빼지 않습니다.
     - seed는 버전 없는 반복 마이그레이션(`R__`)이고 INSERT마다 `ON CONFLICT DO NOTHING`이라, 나중에 `V2` 같은 스키마 마이그레이션이 생겨도 Flyway 검사에 걸리지 않고 다시 실행돼도 안전합니다 (BE -189, 10/20). 처음에는 `V1000__sample_gyms.sql`이라 `V2`가 생기면 BE가 안 뜨는 문제가 있었습니다(-188에서 발견).
     - `DOLJABI_STORAGE_STUB=true` — S3 승인 전까지 가짜 저장소로 업로드 흐름을 시험합니다. 승인되면 이 줄을 지우고 S3 값을 채웁니다.
2. `backend/` 코드와 `backend/Dockerfile` — `feature/…` → `develop` → `release/<버전>` → `master` 순서로 들어옵니다 (10/25 깃플로우, S15P31A203-203). 10/23 `dev → master`(MR !54, S15P31A203-199)로 master에도 들어왔습니다.

## 실행

저장소 루트에서 실행합니다. `up -d backend`는 PostgreSQL·Redis가 꺼져 있으면 같이 올리고, 둘이 `healthy`가 될 때까지 기다린 뒤 BE를 시작합니다.

```bash
docker compose \
  --env-file infra/server/.env \
  -f infra/server/docker-compose.yml \
  build backend
docker compose \
  --env-file infra/server/.env \
  -f infra/server/docker-compose.yml \
  up -d backend
docker compose \
  --env-file infra/server/.env \
  -f infra/server/docker-compose.yml \
  ps
curl -fsS http://127.0.0.1:8080/api/actuator/health
```

예상 결과는 `backend`, `postgres`, `redis` 모두 `healthy`, 그리고 `{"groups":["liveness","readiness"],"status":"UP"}`입니다.

## 손으로 새 버전 배포

평소에는 아래 자동 배포가 합니다. Jenkins 없이 직접 바꿔야 할 때만 씁니다. PostgreSQL·Redis는 그대로 두고 BE만 다시 빌드해서 바꿉니다.

```bash
docker compose \
  --env-file infra/server/.env \
  -f infra/server/docker-compose.yml \
  up -d --build backend
```

## 자동 배포 (Jenkins, S15P31A203-187)

Jenkins 작업 `backend-deploy` 하나가 `develop`·`master` 머지를 둘 다 받습니다. 파이프라인은 `backend/Jenkinsfile`입니다 (S15P31A203-195).
- `master` 머지: 테스트 → 이미지 빌드 → 메인 서버 배포 → MM 카드 "✅ [백엔드] PROD 배포 성공" / "❌ [백엔드] PROD 배포 실패"
- `develop` 머지: 테스트만 합니다. 실패할 때만 MM에 "❌ [백엔드] DEV 테스트 실패" 카드로 알립니다.
- 코드를 받다가 실패하면 브랜치를 몰라서 "❌ [백엔드] 빌드 실패 (브랜치 확인 전)"으로 알립니다. Jenkins 기본 코드 받기를 끄고(`skipDefaultCheckout`) 첫 단계 Checkout에서 받기 때문에, 여기서 실패해도 알림이 갑니다 (10/23 MR !69).
- 이번 머지로 `backend/`가 안 바뀌었으면 아무것도 하지 않습니다. 다시 돌리려면 GitLab 웹훅 Test(기본 브랜치 develop)를 씁니다. Build Now·다시 실행(Replay)은 웹훅이 주는 브랜치 이름이 없어서 코드 받기에서 실패합니다.

```text
이번 머지(첫 부모와 비교)로 backend/ 가 바뀌었나? 아니면 끝
→ develop: ./gradlew test
→ master: 배포 폴더 확인 → ./gradlew test → docker build (doljabi-backend:latest)
          → docker compose up -d --no-deps --no-build --wait backend   (PostgreSQL·Redis는 건드리지 않고, healthy 될 때까지 기다림)
          → MM 카드 알림. 실패하면 마지막 로그 30줄을 붙임 (mm-webhook-url Credential이 없으면 알림만 건너뜀)
```

### 연결 방식

- Jenkins 컨테이너는 서버 Docker를 `docker.sock`으로 씁니다. Jenkins가 만든 이미지와 컨테이너가 서버에 그대로 생깁니다.
- 서버 레포 폴더(`infra/jenkins/.env`의 `DEPLOY_DIR`, 기본 `/home/ubuntu/S15P31A203`)가 Jenkins 안 `/srv/doljabi`에 읽기 전용으로 연결됩니다. 파이프라인은 그 안의 `infra/server/docker-compose.yml`과 `infra/server/.env`를 씁니다.
- `.env`는 서버에 하나만 있습니다. Jenkins Credentials에 복사하지 않습니다.
- 그래서 이 폴더는 master를 따라가야 합니다. `infra/server`가 바뀌어 master에 머지되면 서버에서 `git pull` 합니다.
- `.env`(권한 600)의 소유자 uid가 1000이어야 Jenkins(컨테이너 안 uid 1000)가 읽을 수 있습니다. 서버에서 `id -u ubuntu`로 확인합니다.
- 외부에서 Jenkins로 들어오는 길은 Nginx의 `location = /project/backend-deploy`(POST만) 하나입니다. Jenkins 관리 화면은 계속 SSH 터널로만 엽니다.

### 처음 한 번 설정 (서버를 받은 뒤)

1. 4단계 Nginx·HTTPS와 Jenkins(`infra/jenkins/README.md`)가 떠 있고, [DB.md](DB.md) 절차로 PostgreSQL·Redis가 `healthy`인지 확인합니다. 파이프라인은 `--no-deps`라 DB를 띄우지 않습니다.
2. Jenkins Credentials에 `gitlab-token`, `mm-webhook-url`을 등록합니다 (`infra/SECRETS.md` §2).
3. Jenkins에서 Pipeline 작업 `backend-deploy`를 만듭니다. 이름이 웹훅 주소가 되므로 이 이름 그대로 씁니다. 작업 하나가 develop·master를 둘 다 받습니다.
   - General: 매개변수를 **만들지 않습니다.** `gitlabSourceBranch` 매개변수를 만들면 그 기본값이 웹훅이 넘긴 브랜치를 덮어써서 늘 기본값 브랜치만 빌드됩니다 (10/23 겪음). 브랜치 이름은 GitLab 플러그인이 웹훅을 받을 때 넣어 줍니다
   - Build Triggers: "Build when a change is pushed to GitLab" → Push Events만 켭니다(Approved Merge Requests·Comments도 끔). 고급 → Allowed branches "Filter branches by name" Include에 `develop, master` (입력할 때 HTTP 500 검사 오류가 뜨면 "Allow all branches"로 둬도 됩니다. GitLab 웹훅과 Jenkinsfile이 이미 develop·master만 거릅니다). Secret token을 Generate하고 Save
   - Definition: Pipeline script from SCM → Git, 레포 `https://lab.ssafy.com/s15-final/S15P31A203.git`, Credentials `gitlab-token`
   - Branch Specifier: `origin/${gitlabSourceBranch}`, Script Path: `backend/Jenkinsfile`, **Lightweight checkout 끔** (브랜치 이름에 변수를 쓰려면 꺼야 합니다)
4. GitLab 레포 Settings → Webhooks (Maintainer 권한 필요)
   - URL: `https://<도메인>/project/backend-deploy`
   - Secret token: 3번에서 만든 값 (레포·문서·메신저에 적지 않음)
   - Trigger: Push events. 브랜치는 Regular expression `^(develop|master)$` (이 방식이 없으면 All branches, Jenkins 쪽 필터가 거릅니다). SSL verification 켬
   - 저장 후 Test → Push events 로 Jenkins 빌드가 시작되는지 봅니다.

### 실패했을 때

- 테스트·이미지 빌드에서 실패하면 서버 BE는 그대로입니다.
- 배포 단계에서 새 BE가 `healthy`가 안 되면 빌드 콘솔에 BE 로그 마지막 100줄이 나오고 FAILURE가 됩니다. 이때 새 컨테이너가 남아 있어 BE는 멈춘 상태입니다. 이전 버전으로 자동으로 되돌리지 않습니다. 원인을 고쳐 `dev` → `master`로 다시 머지하거나, 되돌리는 MR을 머지합니다. `dev`에 아직 배포하면 안 되는 작업이 섞여 있으면 `master`에서 fix 브랜치를 땁니다 (노션 03. 깃 브랜치 컨벤션 7절).

### 노트북에서 확인한 것 (10/19)

MR !5 Jenkins 이미지에 가짜 배포 폴더(master의 `infra/server`·`backend/` + 일회용 `.env`)와 로컬 git 저장소를 연결해 `backend-deploy` 작업을 5번 돌렸습니다. DB는 서버처럼 미리 띄워 두었습니다. 확인 후 컨테이너·이미지는 지웠습니다.

- 첫 배포: 성공, 약 3분(테스트 1분 10초 포함). BE `healthy`, `/api/actuator/health` UP
- 같은 코드 재실행: 이미지가 같아 BE 재시작 없음
- 코드 변경: BE만 새 이미지로 교체(Recreate) 후 `healthy`. PostgreSQL·Redis 컨테이너는 그대로
- `REDIS_PASSWORD`를 일부러 틀림: `unhealthy` → 로그에 `WRONGPASS` → FAILURE
- MM Credential이 없을 때 알림만 건너뛰고 빌드 결과는 그대로
- 웹훅 수신은 Nginx 컨테이너로 따로 확인: `POST /project/backend-deploy`만 Jenkins로 넘어가고, 같은 주소 GET은 403, `/`·`/login`·다른 `/project/...`는 404

## 로그

```bash
docker compose \
  --env-file infra/server/.env \
  -f infra/server/docker-compose.yml \
  logs -f --tail 200 backend
```

## 로컬에서 확인한 것 (10/19, Docker Desktop)

임시 폴더에 `backend/`와 이 compose를 복사하고, 일회용 비밀번호를 넣은 `.env`로 띄웠습니다. 확인 후 컨테이너·볼륨은 지웠습니다.

- `backend`, `postgres`, `redis` 모두 `healthy`, 호스트에서 `127.0.0.1:8080/api/actuator/health` → HTTP 200, `status: UP`
- BE 로그: 프로필 `dev`로 기동, `postgres:5432` 접속, Flyway V1 적용
- BE 컨테이너에서 `https://www.googleapis.com` 접속 HTTP 200 (`doljabi-app`으로 밖에 나갈 수 있음)
- `postgres`·`redis`는 `doljabi-data`에만 붙어 있고 호스트 포트 바인딩 없음(`{}`)
- BE 컨테이너 사용자 `spring` (root 아님)
- `dev` 프로필만으로는 `db/seed`(샘플 암장)가 적용되지 않음. `application-local.yml`에만 seed 경로가 있어서, dev 서버는 `.env`의 `SPRING_FLYWAY_LOCATIONS`로 넣음 (S15P31A203-188)
- dev 전용 두 줄을 넣은 `.env.example` 그대로 띄움 (10/19, -188): Flyway `V1`·`V1000 sample gyms` 적용(`gym` 2행), 로그 `저장소 모드: stub`, health UP. 이후 seed가 `R__sample_gyms.sql`로 바뀜(-189)
- 10/20 재확인 (-191, backend/dev `35e5ad0`): Flyway `V1`, 반복 마이그레이션 `sample gyms` 적용(`gym` 2행), stub, health UP. 시험용 `V2`를 추가해도 `V2`만 적용되고 BE가 정상으로 뜸, `gym` 2행 그대로(중복 없음)

## 아직 정하지 않은 것

- JVM 메모리: 서버 사양을 받은 뒤 `JAVA_TOOL_OPTIONS`(예: `-XX:MaxRAMPercentage=75`)와 컨테이너 메모리 제한을 정합니다.

## 서버 수령 후 검증할 항목

- ✅ 실제 서버에서 이미지 빌드와 세 컨테이너 `healthy` (10/23)
- ✅ Nginx를 거친 `https://<도메인>/api/actuator/health` 응답 (10/23)
- ✅ 외부에서 8080에 직접 접근할 수 없는지 (10/23)
- AI 서버 보안 그룹에 메인 서버 IP를 허용한 뒤 BE → AI 서버 `:8000` 접속
- GitLab 웹훅 Test로 `backend-deploy` 빌드가 시작되는지, `master` 머지 후 자동 배포 → `https://<도메인>/api/actuator/health` UP

## 서버에서 처음 손으로 배포한 결과 (10/23, S15P31A203-199)

`dev → master`(MR !54)로 master에 BE 코드를 넣은 뒤, 서버 레포를 master로 pull 하고 위 "실행" 절차대로 띄웠습니다.

| 확인 | 결과 |
|---|---|
| `.env` | `.env.example`에서 만든 파일에 `GOOGLE_WEB_CLIENT_ID`(Jira -115)만 채움. `AI_SERVER_URL`은 AI 서버가 생길 때까지 비워 둠. 권한 `600`, 소유자 uid `1000` |
| 이미지 빌드 | `doljabi-backend:latest` 약 87초 (Gradle 의존성 27초, bootJar 35초) |
| 컨테이너 | `backend`·`postgres`·`redis` 모두 `healthy`, BE는 `127.0.0.1:8080`에만 열림 |
| health | `http://127.0.0.1:8080/api/actuator/health`와 `https://k15a203.p.ssafy.io/api/actuator/health` 모두 `UP` |
| 로그 | 프로필 `dev`, Flyway `V1 init`·반복 마이그레이션 `sample gyms` 적용, `저장소 모드: stub`, 약 12초 만에 기동 |
| DB 계정 | `pg_stat_activity`에서 BE 연결은 앱 계정 `doljabi`(10개, 커넥션 풀). 관리자 `postgres`는 확인용 psql 1개뿐 (S15P31A203-71 조건 4) |
| 샘플 데이터 | `gym` 2행 |
| 외부 차단 | PC에서 8080 접속 `False` |

- AI 서버 주소가 비어 있어도 BE는 뜹니다. BE 설정에 필수 값 검사가 없어서, 빈 값이면 해당 기능(로그인 토큰 검사·AI 분석 요청)을 쓸 때만 실패합니다.

## Jenkins 자동 배포 서버 확인 (10/23, S15P31A203-195)

| 확인 | 결과 |
|---|---|
| Jenkins 작업 `backend-deploy`, GitLab 웹훅 | 웹훅 Test → HTTP 200, Jenkins 빌드 생성 |
| 처음 겪은 문제 | 작업 매개변수 `gitlabSourceBranch`(기본값 `master`) 때문에 dev 웹훅이 와도 master 를 빌드해 BE 를 다시 배포함 (같은 코드라 서버 영향 없음) → 매개변수를 지우고 해결 |
| dev | 웹훅 Test → 테스트만 하고 성공, MM 알림 없음 (설계대로) |
| master | 실제 머지(MR !58) → 테스트·이미지 빌드·배포 성공, MM 알림, 뒤이어 `https://k15a203.p.ssafy.io/api/actuator/health` UP |
| 건너뛰기 | `backend/` 가 안 바뀐 머지(MR !60)에서 콘솔에 "안 함", 알림 없음 |
| 코드 받기 실패 | 다시 실행(Replay)에서 코드 받기가 실패했는데 "❌ DEV 백엔드 테스트 실패" 카드가 안 옴. post 가 작업 폴더 없이 돌아서였음 → `skipDefaultCheckout` + Checkout 단계로 고침 (MR !69). 실패 카드와 마지막 로그는 임시 작업 `alert-test`(같은 알림 코드)로 확인하고 작업은 지움 |
| 파트 표시 | MR !70 master 머지 → `backend/Jenkinsfile` 만 바뀌어 같은 코드로 다시 배포, "✅ [백엔드] PROD 배포 성공", health UP |
