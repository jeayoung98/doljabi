# 운영 PostgreSQL·Redis

메인 서버에서 PostgreSQL 16과 Redis 8을 실행하기 위한 설정입니다. 이 문서는 서버를 받기 전에 준비한 절차이며, 실제 서버 검증 결과는 포함하지 않습니다.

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

```dotenv
POSTGRES_DB=doljabi
POSTGRES_USER=doljabi
POSTGRES_PASSWORD=<직접 생성한 긴 비밀번호>
REDIS_PASSWORD=<직접 생성한 긴 비밀번호>
```

`.env`는 이미 `.gitignore`에 포함되어 있습니다. 비밀번호 입력은 서버에서 사람이 직접 하며, 명령행 인자·셸 히스토리·문서·메신저에는 값을 남기지 않습니다.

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

## 서버 수령 후 별도 검증할 항목

다음은 현재 PC에서 성공했다고 판단하지 않습니다. 실제 서버 적용·영속성 검증 이슈에서 수행합니다.

- 두 컨테이너가 실제 서버에서 `healthy`가 되는지
- PostgreSQL 테스트 데이터를 넣고 컨테이너·Docker 재시작 후에도 남는지
- Redis AOF 데이터가 재시작 후에도 남는지
- 외부 네트워크에서 5432·6379에 접근할 수 없는지
- BE 컨테이너가 `doljabi-data` 네트워크에서 두 서비스에 연결되는지
