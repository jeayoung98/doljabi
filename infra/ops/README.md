# 운영 기본

[인프라 세팅 가이드](https://app.notion.com/p/3fc239a7dca780ee9c9ef223a2993d5e)의 8단계 중 서버 전에 준비할 수 있는 PostgreSQL 백업·복구와 Docker 디스크·로그 관리 도구예요.

## 안전 원칙

- 백업 파일에는 운영 데이터가 들어 있으므로 디렉터리는 `700`, 파일은 `600`으로 만들어요.
- 백업은 임시 파일에 만든 뒤 `pg_restore --list` 검사를 통과해야 최종 이름으로 바꿔요.
- 복구는 운영 DB를 덮어쓰지 않고 항상 새 DB에 해요.
- 자동 정리는 dangling 이미지 중 7일 이상 지난 것만 대상으로 해요. 볼륨과 사용 중 이미지는 지우지 않아요.
- 같은 서버 디스크의 백업만으로는 EC2 디스크 손실에 대비할 수 없어요. S3 사용이 승인되면 암호화된 외부 보관을 별도 작업으로 추가해야 해요.

## 서버 전에 검사

Git Bash 또는 Linux에서 실행해요.

```bash
bash infra/ops/check-scripts.sh
git diff --check
```

현재 PC에 Docker가 없으면 스크립트 문법·위험한 정리 명령·systemd 렌더링만 검사해요. 실제 백업과 복구는 서버에서 별도로 리허설해야 해요.

## 수동 백업

PostgreSQL 컨테이너가 `healthy`이고 `infra/server/.env` 권한이 `600`인지 먼저 확인해요.

```bash
chmod 600 infra/server/.env
bash infra/ops/backup-postgres.sh
ls -lh ~/backups/postgres
```

기본값은 매번 custom-format dump와 SHA-256 파일을 만들고, 7일보다 오래된 백업을 삭제해요. 경로와 보관 기간은 필요할 때만 환경 변수로 바꿔요.

```bash
BACKUP_DIR=/home/ubuntu/backups/postgres \
RETENTION_DAYS=7 \
bash infra/ops/backup-postgres.sh
```

비밀번호는 명령행에 넣지 않아요. 스크립트는 Compose의 `postgres` 컨테이너 환경변수를 사용해요.

## 매일 자동 백업

예시는 레포가 `/home/ubuntu/S15P31A203`에 있고 실행 사용자가 `ubuntu`인 경우예요. 실제 경로가 다르면 렌더링 인자를 바꿔요.

```bash
sudo install -d -o ubuntu -g ubuntu -m 0700 /home/ubuntu/backups/postgres
bash infra/ops/render-systemd.sh \
  /home/ubuntu/S15P31A203 \
  ubuntu \
  /home/ubuntu/backups/postgres \
  /tmp/doljabi-systemd
sudo install -m 0644 /tmp/doljabi-systemd/doljabi-postgres-backup.service /etc/systemd/system/
sudo install -m 0644 /tmp/doljabi-systemd/doljabi-postgres-backup.timer /etc/systemd/system/
sudo systemctl daemon-reload
```

타이머를 켜기 전에 한 번 수동 실행해서 성공한 백업 파일을 확인해요.

```bash
sudo systemctl start doljabi-postgres-backup.service
sudo systemctl status doljabi-postgres-backup.service --no-pager
sudo journalctl -u doljabi-postgres-backup.service -n 100 --no-pager
ls -lh /home/ubuntu/backups/postgres
```

성공한 뒤 매일 `03:15 Asia/Seoul` 실행을 켜요. 서버가 꺼져 있던 시간의 작업은 다음 부팅 후 한 번 실행돼요.

```bash
sudo systemctl enable --now doljabi-postgres-backup.timer
systemctl list-timers doljabi-postgres-backup.timer
```

## 복구 리허설

복구 스크립트는 기존 DB가 있으면 중단해요. 운영 DB 이름 대신 새로운 검증용 DB 이름을 사용해요.

```bash
bash infra/ops/restore-postgres.sh \
  /home/ubuntu/backups/postgres/postgres-YYYYMMDDTHHMMSS+0900.dump \
  doljabi_restore_YYYYMMDD
```

복구 후에는 테이블 수와 핵심 데이터를 사람이 확인해요. 실패한 복구 DB는 원인 조사 전에 자동으로 삭제하지 않아요. 확인이 끝난 검증 DB 삭제는 대상 이름을 다시 확인한 뒤 PostgreSQL 관리자 명령으로 별도 수행해요.

운영 DB와 복구 DB의 표별 행 수를 비교해요. 마지막 줄이 `표·행 수 같음`이면 돼요. 다르면 백업 뒤에 앱이 새로 쓴 데이터일 수 있어요.

```bash
q="select table_name || ' ' || (xpath('/row/c/text()', query_to_xml(format('select count(*) as c from %I.%I', table_schema, table_name), false, true, '')))[1]::text from information_schema.tables where table_schema = 'public' and table_type = 'BASE TABLE' order by 1"
dc="docker compose --env-file infra/server/.env -f infra/server/docker-compose.yml"
$dc exec -T -e Q="$q" postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -tA -c "$Q"' > /tmp/rows-live.txt && $dc exec -T -e Q="$q" postgres sh -c 'psql -U "$POSTGRES_USER" -d doljabi_restore_YYYYMMDD -tA -c "$Q"' > /tmp/rows-restore.txt
cat /tmp/rows-live.txt; diff /tmp/rows-live.txt /tmp/rows-restore.txt && echo "표·행 수 같음"
```

확인이 끝나면 검증 DB만 지워요. 남은 DB 목록에 검증 DB 이름이 없으면 돼요.

```bash
$dc exec -T postgres dropdb -U postgres doljabi_restore_YYYYMMDD
$dc exec -T postgres psql -U postgres -tAc "select datname from pg_database order by 1"
```

## 디스크·로그 점검

조회만 하는 기본 실행부터 해요.

```bash
bash infra/ops/docker-maintenance.sh
docker compose --env-file infra/server/.env -f infra/server/docker-compose.yml logs --tail=200 postgres redis
```

출력으로 사용량을 확인한 뒤 오래된 dangling 이미지만 정리해요.

```bash
bash infra/ops/docker-maintenance.sh --prune
```

이 스크립트는 `docker system prune -a`, `docker volume prune`, `docker compose down -v`를 실행하지 않아요. Docker 로그는 서버 기본 세팅과 Compose 양쪽에서 파일당 10MB, 3개로 제한돼요.

컨테이너 로그 파일은 root 만 읽을 수 있어요. sudo 없이 돌리면 로그 제한(`10m x 3`)만 보이고, 크기까지 보려면 sudo 로 돌려요.

```bash
sudo bash infra/ops/docker-maintenance.sh
```

## 서버에서 완료로 볼 조건

- systemd one-shot 백업 성공과 `.dump`·`.sha256` 생성
- 다음 날 timer 실행 기록 확인
- 새 DB 이름으로 복구 성공 후 핵심 데이터 확인
- 8일보다 오래된 테스트 백업이 정책대로 정리되는지 확인
- 외부 저장소가 생기면 최신 백업을 서버 밖에서도 복원할 수 있는지 확인
- release keystore 백업 위치를 팀이 정하고 실제 사본을 확인

## 서버에서 확인한 것 (10/23, S15P31A203-73)

레포 `/home/ubuntu/S15P31A203`(master), 백업 폴더 `/home/ubuntu/backups/postgres`, 실행 사용자 `ubuntu`.

| 확인 | 결과 |
|---|---|
| 손 백업 | `backup-postgres.sh` → `.dump`(36KB)·`.sha256`, 둘 다 권한 600 |
| systemd 1회 | `systemctl start doljabi-postgres-backup.service` 성공. `ProtectHome=read-only` 에서도 docker 명령 문제없음 |
| 매일 타이머 | `enable --now` 함. 첫 실행 10/24 03:22 (무작위 지연 10분 안) → `백업 완료: postgres-20261024T032229+0900.dump`, 다음 실행은 10/25 새벽 |
| 복구 | `doljabi_restore_20261023` 에 복구, 체크섬 OK. 운영 DB 와 표 12개 행 수 같음 (`gym` 2, `gym_color_grade` 7, `problem` 3, `route_answer` 1, `flyway_schema_history` 2, 나머지 7개 0). 확인 뒤 검증 DB 삭제 |
| 7일 보관 | 8일 전 날짜로 만든 가짜 백업 2개가 다음 백업 때 지워짐 |
| 디스크 | 루트 5% (309G 중 15G), unhealthy·재시작 중 컨테이너 없음 |
| 로그 | 컨테이너 4개 모두 제한 `10m x 3`. 크기(sudo)는 backend 20K, postgres 16K, redis 16K, jenkins 604K. sudo 없이는 크기를 못 읽어서 스크립트가 제한을 같이 보여 주게 고침 |
| 이미지 정리 | `--prune` → 0B (7일 넘은 dangling 이미지 없음). 빌드 캐시 4.4GB(정리 가능 1.6GB)는 이 스크립트 대상이 아니라 그대로 둠 |
| 범위 밖 | 서버 밖(S3) 보관·복구는 교보재 승인 뒤 새 작업으로. release 키 백업은 S15P31A203-83 |
