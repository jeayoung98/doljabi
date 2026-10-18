#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
사용: backup-postgres.sh

선택 환경 변수:
  COMPOSE_FILE   기본: <repo>/infra/server/docker-compose.yml
  ENV_FILE       기본: <repo>/infra/server/.env
  BACKUP_DIR     기본: $HOME/backups/postgres
  RETENTION_DAYS 기본: 7
EOF
}

if [ "${1:-}" = "--help" ]; then
  usage
  exit 0
fi
[ "$#" -eq 0 ] || { usage >&2; exit 2; }

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd "$script_dir/../.." && pwd)
compose_file=${COMPOSE_FILE:-$repo_root/infra/server/docker-compose.yml}
env_file=${ENV_FILE:-$repo_root/infra/server/.env}
backup_dir=${BACKUP_DIR:-$HOME/backups/postgres}
retention_days=${RETENTION_DAYS:-7}

[[ "$retention_days" =~ ^[1-9][0-9]*$ ]] || {
  echo "RETENTION_DAYS는 1 이상의 정수여야 해요" >&2
  exit 1
}
[ -f "$compose_file" ] || { echo "compose 파일이 없어요: $compose_file" >&2; exit 1; }
[ -f "$env_file" ] || { echo "환경변수 파일이 없어요: $env_file" >&2; exit 1; }
[ "$(stat -c '%a' "$env_file")" = "600" ] || {
  echo "환경변수 파일 권한을 600으로 바꾸세요: chmod 600 $env_file" >&2
  exit 1
}
command -v docker >/dev/null 2>&1 || { echo "docker 명령이 없어요" >&2; exit 1; }
command -v flock >/dev/null 2>&1 || { echo "flock 명령이 없어요 (util-linux 설치 필요)" >&2; exit 1; }
command -v sha256sum >/dev/null 2>&1 || { echo "sha256sum 명령이 없어요" >&2; exit 1; }

umask 077
mkdir -p "$backup_dir"
chmod 0700 "$backup_dir"

exec 9>"$backup_dir/.backup.lock"
flock -n 9 || { echo "다른 PostgreSQL 백업이 실행 중이에요" >&2; exit 1; }

compose=(docker compose --env-file "$env_file" -f "$compose_file")
"${compose[@]}" config --quiet
"${compose[@]}" ps --services --status running | grep -Fxq postgres || {
  echo "postgres 컨테이너가 실행 중이 아니에요" >&2
  exit 1
}

timestamp=$(date +%Y%m%dT%H%M%S%z)
final_file="$backup_dir/postgres-$timestamp.dump"
partial_file="$final_file.partial"
trap 'rm -f "$partial_file"' EXIT

"${compose[@]}" exec -T postgres sh -ceu '
  exec pg_dump \
    --format=custom \
    --compress=6 \
    --no-owner \
    --no-privileges \
    --username="$POSTGRES_USER" \
    --dbname="$POSTGRES_DB"
' > "$partial_file"

[ -s "$partial_file" ] || { echo "빈 백업 파일이 만들어졌어요" >&2; exit 1; }
"${compose[@]}" exec -T postgres pg_restore --list < "$partial_file" >/dev/null

mv "$partial_file" "$final_file"
chmod 0600 "$final_file"
(
  cd "$backup_dir"
  sha256sum "$(basename "$final_file")" > "$(basename "$final_file").sha256"
  chmod 0600 "$(basename "$final_file").sha256"
)

# 최소 RETENTION_DAYS x 24시간은 보존한다. 현재 백업과 잠금 파일은 대상이 아니다.
find "$backup_dir" -maxdepth 1 -type f \
  \( -name 'postgres-*.dump' -o -name 'postgres-*.dump.sha256' \) \
  -mmin "+$((retention_days * 1440))" -delete

echo "백업 완료: $final_file"
echo "보관 정책: ${retention_days}일보다 오래된 백업 삭제"
