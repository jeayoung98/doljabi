# 운영 PostgreSQL·Redis

메인 서버에서 PostgreSQL 16과 Redis 8을 실행하기 위한 설정입니다. 서버를 받기 전에 준비한 절차(-68)에 계정 분리와 버전 고정(S15P31A203-71)을 더했습니다.

## 계정과 버전

| 항목 | 값 | 왜 |
|---|---|---|
| PostgreSQL 관리자 | `postgres` (슈퍼유저), 비밀번호 `POSTGRES_ADMIN_PASSWORD` | 사람이 관리할 때만 써요. BE 컨테이너에는 이 비밀번호를 넘기지 않아요 (compose 에서 비움) |
| PostgreSQL 앱 계정 | `POSTGRES_USER`(`doljabi`) / `POSTGRES_PASSWORD` | BE 가 붙는 계정. `doljabi` DB 의 주인이라 테이블은 만들지만 슈퍼유저·DB 생성·계정 생성은 못 해요. BE 가 뚫려도 서버 명령 실행(`COPY ... PROGRAM`)이나 다른 DB 접근은 막혀요 |
| 이미지 | `postgres:16.15`, `redis:8.10.2` | 패치 버전까지 고정해서, 다시 받을 때 모르는 버전으로 바뀌지 않게요. 올릴 때는 compose 의 이 두 줄을 바꾸고 아래 취약점 검사를 다시 해요 |

- 앱 계정은 `postgres-init/01-app-user.sh` 가 **빈 볼륨으로 처음 뜰 때 한 번만** 만들어요. 이미 만들어진 DB 에는 다시 돌지 않아요. 계정 이름·비밀번호를 바꾸려면 관리자로 직접 `ALTER ROLE` 해요.
- 관리할 때는 서버 안에서 비밀번호 없이 들어가요 (컨테이너 안 소켓 접속은 이미지 기본값이 trust): `docker compose ... exec postgres psql -U postgres -d doljabi`
- 확장 기능 설치(`CREATE EXTENSION`)처럼 슈퍼유저만 되는 일은 BE 마이그레이션에서 못 해요. 필요해지면 관리자로 한 번 설치해요.
- 로컬(`infra/local`)은 계정 하나 그대로예요.

## 보안 원칙

- 호스트 포트를 공개하지 않습니다. compose에 `ports`가 없으므로 5432와 6379는 인터넷이나 호스트에서 직접 접근할 수 없습니다.
- 두 서비스는 내부 Docker 네트워크 `doljabi-data`에서만 통신합니다.
- BE 컨테이너(compose의 `backend` 서비스)는 같은 네트워크에 연결돼 `postgres:5432`, `redis:6379`로 접근합니다. BE 컨테이너에서 `localhost`를 사용하면 안 됩니다. BE 실행은 [BACKEND.md](BACKEND.md)를 봅니다.
- AWS Security Group과 ufw에도 5432·6379 인바운드 규칙을 추가하지 않습니다.
- 실제 비밀번호는 `.env`에만 넣고 Git, Jira, MR, 노션, 메신저에 남기지 않습니다.

## 필요한 환경 변수

MR !4의 `infra/server/.env.example`을 `.env`로 복사한 뒤 아래 값을 채웁니다. 변수 이름은 로컬 개발 환경과 동일합니다.

처음 만들 때부터 소유자만 읽고 쓸 수 있게 권한을 제한합니다. 이미 파일이 있으면 덮어쓰지 않고 권한만 바로잡습니다.

```bash
umask 077
test -e infra/server/.env || cp infra/server/.env.example infra/server/.env
chmod 600 infra/server/.env
test "$(stat -c '%a' infra/server/.env)" = "600"
```

비밀번호 세 개(`POSTGRES_PASSWORD`, `POSTGRES_ADMIN_PASSWORD`, `REDIS_PASSWORD`)는 서버에서 무작위로 만들어 바로 넣어요. 값이 화면·셸 히스토리·명령 인자에 나오지 않고, 이미 채워진 값은 건드리지 않아요.

```bash
umask 077
for k in POSTGRES_PASSWORD POSTGRES_ADMIN_PASSWORD REDIS_PASSWORD; do
  if ! grep -q "^$k=." infra/server/.env; then
    v=$(openssl rand -hex 24)
    { grep -v "^$k=" infra/server/.env; printf '%s=%s\n' "$k" "$v"; } > infra/server/.env.tmp
    mv infra/server/.env.tmp infra/server/.env
  fi
done
unset v
chmod 600 infra/server/.env
grep -cE '^(POSTGRES_PASSWORD|POSTGRES_ADMIN_PASSWORD|REDIS_PASSWORD)=.+' infra/server/.env   # 3 이면 됨
```

BE 는 `.env` 에서 앱 계정 비밀번호와 Redis 비밀번호를 읽어요. 사람이 이 값을 알 필요는 없어요. `.env`는 이미 `.gitignore`에 포함되어 있고, 값은 Git, Jira, MR, 노션, 메신저에 남기지 않습니다.

## 서버에서 처음 실행

저장소 루트에서 실행합니다.

```bash
test -f infra/server/.env
test "$(stat -c '%a' infra/server/.env)" = "600"
docker compose \
  --env-file infra/server/.env \
  -f infra/server/docker-compose.yml \
  config --quiet
docker compose \
  --env-file infra/server/.env \
  -f infra/server/docker-compose.yml \
  up -d postgres redis
docker compose \
  --env-file infra/server/.env \
  -f infra/server/docker-compose.yml \
  ps
```

`postgres`와 `redis`가 모두 `healthy`가 되면 기동 자체는 정상입니다.

`up -d` 뒤에 서비스 이름을 붙이는 이유: 같은 compose에 `backend` 서비스도 있어서, 이름 없이 `up -d` 하면 BE 이미지까지 빌드하려고 합니다. BE 코드는 backend 브랜치를 거쳐 master에 들어오므로 master 체크아웃만으로는 BE를 빌드할 수 없습니다.

## 내부 동작 확인

```bash
docker compose \
  --env-file infra/server/.env \
  -f infra/server/docker-compose.yml \
  exec postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "select 1"'

docker compose \
  --env-file infra/server/.env \
  -f infra/server/docker-compose.yml \
  exec redis sh -c 'redis-cli --no-auth-warning -a "$REDIS_PASSWORD" ping'
```

예상 결과는 각각 한 행의 `1`과 `PONG`입니다.

호스트 포트가 공개되지 않았는지는 다음 명령으로 확인합니다. 두 결과 모두 `{}`여야 합니다.

```bash
docker inspect "$(docker compose --env-file infra/server/.env -f infra/server/docker-compose.yml ps -q postgres)" \
  --format '{{json .HostConfig.PortBindings}}'
docker inspect "$(docker compose --env-file infra/server/.env -f infra/server/docker-compose.yml ps -q redis)" \
  --format '{{json .HostConfig.PortBindings}}'
```

## 재시작과 컨테이너 복구

컨테이너 재시작은 named volume의 데이터를 지우지 않습니다.

```bash
docker compose \
  --env-file infra/server/.env \
  -f infra/server/docker-compose.yml \
  restart
```

컨테이너를 다시 만들어야 할 때도 `down -v`는 사용하지 않습니다.

```bash
docker compose \
  --env-file infra/server/.env \
  -f infra/server/docker-compose.yml \
  down
docker compose \
  --env-file infra/server/.env \
  -f infra/server/docker-compose.yml \
  up -d postgres redis
```

`down`은 BE 컨테이너도 내립니다. BE를 다시 올리는 방법은 [BACKEND.md](BACKEND.md)에 있습니다.

`docker compose down -v`는 PostgreSQL과 Redis 볼륨을 삭제합니다. 데이터를 버리기로 명시적으로 결정한 경우가 아니면 실행하지 않습니다. Named volume은 백업이 아니며, `pg_dump`와 보관 주기는 운영 기본 설정 이슈에서 추가합니다.

## 서버 검증 (S15P31A203-71)

저장소 루트에서, `C` 를 줄임말로 써요.

```bash
C="docker compose --env-file infra/server/.env -f infra/server/docker-compose.yml"
```

**계정 분리** — `doljabi` 는 슈퍼유저가 아니고 DB 주인이어야 해요.

```bash
$C exec postgres psql -U postgres -d doljabi -tAc \
  "select rolname, rolsuper, rolcreatedb, rolcreaterole from pg_roles where rolname in ('postgres','doljabi') order by 1"
$C exec postgres psql -U postgres -d doljabi -tAc \
  "select pg_get_userbyid(datdba) from pg_database where datname='doljabi'"
```

예상: `doljabi|f|f|f`, `postgres|t|t|t`, 주인 `doljabi`.

**영속성** — 테스트 데이터를 넣고 컨테이너와 Docker 를 재시작한 뒤에도 남는지 봐요.

```bash
$C exec postgres sh -c 'PGPASSWORD="$APP_DB_PASSWORD" psql -h 127.0.0.1 -U "$APP_DB_USER" -d "$POSTGRES_DB" -c "create table if not exists infra_check(note text); insert into infra_check values (now()::text)"'
$C exec redis sh -c 'redis-cli --no-auth-warning -a "$REDIS_PASSWORD" set infra:check ok'
$C restart postgres redis
sudo systemctl restart docker
$C ps
$C exec postgres psql -U postgres -d doljabi -tAc "select count(*) from infra_check"
$C exec redis sh -c 'redis-cli --no-auth-warning -a "$REDIS_PASSWORD" get infra:check'
$C exec postgres psql -U postgres -d doljabi -c "drop table infra_check"
$C exec redis sh -c 'redis-cli --no-auth-warning -a "$REDIS_PASSWORD" del infra:check'
```

**내부 네트워크** — BE 가 붙을 네트워크(`doljabi-data`)에서 두 서비스가 보이는지 임시 컨테이너로 확인해요. 실제 BE 연결은 BE 를 띄울 때(INF-8) 다시 봐요.

```bash
docker run --rm --network doljabi-data postgres:16.15 pg_isready -h postgres -p 5432
docker run --rm --network doljabi-data redis:8.10.2 redis-cli -h redis ping   # NOAUTH 가 나오면 연결은 된 것
```

**외부 차단** — 노트북 PowerShell 에서 둘 다 `False` 여야 해요.

```powershell
(Test-NetConnection k15a203.p.ssafy.io -Port 5432).TcpTestSucceeded
(Test-NetConnection k15a203.p.ssafy.io -Port 6379).TcpTestSucceeded
```

**취약점 검사** — Trivy 를 컨테이너로 한 번 돌려요. 높음·심각 단계만 봐요.

```bash
for img in postgres:16.15 redis:8.10.2; do
  docker run --rm -v /var/run/docker.sock:/var/run/docker.sock aquasec/trivy:latest image --quiet --severity HIGH,CRITICAL --ignore-unfixed "$img"
done
```

결과에 고칠 수 있는 높음·심각 취약점이 있으면 더 새 패치 버전이 있는지 보고 compose 의 버전을 올려요.

## 서버 검증 결과 (10/22)

| 확인 | 결과 |
|---|---|
| healthy | `postgres:16.15`, `redis:8.10.2` 둘 다 healthy. 첫 실행 로그에 `01-app-user.sh` → `CREATE ROLE`, `ALTER DATABASE` |
| 계정 분리 | `doljabi|f|f|f`(슈퍼유저·DB 생성·계정 생성 없음), `postgres|t|t|t`, DB 주인 `doljabi`, 앱 계정 로그인 됨. 앱 계정으로 테이블 만들기 됨(BE 마이그레이션 가능) |
| 영속성 | 컨테이너 재시작 + `systemctl restart docker` 뒤에도 PostgreSQL 행·Redis 키 남음. Docker 재시작 뒤 Jenkins 도 다시 뜸 |
| 내부 네트워크 | 임시 컨테이너로 `doljabi-data` 에서 `postgres:5432 accepting connections`, Redis 응답(NOAUTH). 실제 BE 연결은 BE 서버 적용 때 다시 확인 |
| 외부 차단 | 노트북에서 5432·6379·9090 모두 `False` |
| 취약점 (높음·심각, 고칠 수 있는 것) | `redis:8.10.2` 0개. `postgres:16.15` 26개는 **전부 `usr/local/bin/gosu`** 의 Go 표준 라이브러리(1.24.6) |

**gosu 26개를 받아들인 이유:** gosu 는 컨테이너가 켜질 때 한 번 root 권한을 postgres 사용자로 낮추고 바로 끝나는 작은 Go 프로그램이에요. 네트워크를 쓰지 않고 바깥 입력을 받지 않아서, 나온 Go 표준 라이브러리 취약점(대부분 네트워크·HTTP 처리)이 닿을 길이 없어요. PostgreSQL 자체와 OS 패키지 쪽은 0개예요. 오늘(10/22) 다시 빌드된 16.15 에도 그대로라 버전을 올려도 없어지지 않아요. 새 패치 버전이 나오면 다시 검사해요.
