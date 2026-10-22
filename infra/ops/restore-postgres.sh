#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
사용: restore-postgres.sh <backup.dump> <new_database_name>

기존 DB를 덮어쓰지 않고 반드시 새 DB를 만든 뒤 복구합니다.
예: restore-postgres.sh ~/backups/postgres/postgres-20261019T031500+0900.dump doljabi_restore_20261019
EOF
}

if [ "${1:-}" = "--help" ]; then
  usage
  exit 0
fi
[ "$#" -eq 2 ] || { usage >&2; exit 2; }

backup_file=$1
target_db=$2
[[ "$target_db" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || {
  echo "DB 이름에는 영문자, 숫자, 밑줄만 사용할 수 있어요: $target_db" >&2
  exit 1
}
[ -s "$backup_file" ] || { echo "백업 파일이 없거나 비어 있어요: $backup_file" >&2; exit 1; }

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd "$script_dir/../.." && pwd)
compose_file=${COMPOSE_FILE:-$repo_root/infra/server/docker-compose.yml}
env_file=${ENV_FILE:-$repo_root/infra/server/.env}

[ -f "$compose_file" ] || { echo "compose 파일이 없어요: $compose_file" >&2; exit 1; }
[ -f "$env_file" ] || { echo "환경변수 파일이 없어요: $env_file" >&2; exit 1; }
[ "$(stat -c '%a' "$env_file")" = "600" ] || {
  echo "환경변수 파일 권한을 600으로 바꾸세요: chmod 600 $env_file" >&2
  exit 1
}
command -v docker >/dev/null 2>&1 || { echo "docker 명령이 없어요" >&2; exit 1; }

checksum_file="$backup_file.sha256"
if [ -f "$checksum_file" ]; then
  (
    cd "$(dirname "$backup_file")"
    sha256sum -c "$(basename "$checksum_file")"
  )
else
  echo "주의: SHA-256 파일이 없어 체크섬 검사를 건너뜁니다" >&2
fi

compose=(docker compose --env-file "$env_file" -f "$compose_file")
"${compose[@]}" config --quiet
"${compose[@]}" exec -T postgres pg_restore --list < "$backup_file" >/dev/null

if "${compose[@]}" exec -T postgres sh -ceu '
  psql --tuples-only --no-align --username="$POSTGRES_USER" --dbname=postgres \
    --command="SELECT datname FROM pg_database"
' | grep -Fxq "$target_db"; then
  echo "대상 DB가 이미 있어 덮어쓰지 않았어요: $target_db" >&2
  exit 1
fi

# 관리자(postgres)로 만들되 DB 주인과 복구한 테이블 주인은 앱 계정으로 둔다. 그래야 BE 가 이 DB 로 바꿔 붙어도 그대로 쓴다 (S15P31A203-71)
"${compose[@]}" exec -T -e RESTORE_DB="$target_db" postgres sh -ceu '
  exec createdb --username="$POSTGRES_USER" --owner="$APP_DB_USER" --template=template0 "$RESTORE_DB"
'

if ! "${compose[@]}" exec -T -e RESTORE_DB="$target_db" postgres sh -ceu '
  exec pg_restore \
    --username="$POSTGRES_USER" \
    --role="$APP_DB_USER" \
    --dbname="$RESTORE_DB" \
    --no-owner \
    --no-privileges \
    --exit-on-error
' < "$backup_file"; then
  echo "복구가 실패했습니다. 원인 확인을 위해 새 DB를 자동 삭제하지 않았어요: $target_db" >&2
  exit 1
fi

"${compose[@]}" exec -T -e RESTORE_DB="$target_db" postgres sh -ceu '
  exec psql --username="$POSTGRES_USER" --dbname="$RESTORE_DB" \
    --command="SELECT current_database(), now();"
'

echo "새 DB로 복구 완료: $target_db"
echo "애플리케이션을 전환하기 전에 테이블 수와 핵심 데이터를 별도로 확인하세요"
