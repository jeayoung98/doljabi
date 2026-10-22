#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
사용: render-systemd.sh <repo_root> <run_user> <backup_dir> <output_dir>

예:
  render-systemd.sh /home/ubuntu/S15P31A203 ubuntu /home/ubuntu/backups/postgres /tmp/doljabi-systemd
EOF
  exit 2
}

if [ "${1:-}" = "--help" ]; then
  cat <<'EOF'
사용: render-systemd.sh <repo_root> <run_user> <backup_dir> <output_dir>
EOF
  exit 0
fi
[ "$#" -eq 4 ] || usage
repo_root=$1
run_user=$2
backup_dir=$3
output_dir=$4

[[ "$repo_root" =~ ^/[A-Za-z0-9._/-]+$ ]] || { echo "repo_root는 공백 없는 절대 경로여야 해요" >&2; exit 1; }
[[ "$backup_dir" =~ ^/[A-Za-z0-9._/-]+$ ]] || { echo "backup_dir는 공백 없는 절대 경로여야 해요" >&2; exit 1; }
[[ "$run_user" =~ ^[a-z_][a-z0-9_-]*$ ]] || { echo "run_user 형식이 올바르지 않아요" >&2; exit 1; }

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "$output_dir"

sed \
  -e "s|__REPO_ROOT__|$repo_root|g" \
  -e "s|__RUN_USER__|$run_user|g" \
  -e "s|__BACKUP_DIR__|$backup_dir|g" \
  "$script_dir/systemd/doljabi-postgres-backup.service.template" \
  > "$output_dir/doljabi-postgres-backup.service"

cp "$script_dir/systemd/doljabi-postgres-backup.timer" \
  "$output_dir/doljabi-postgres-backup.timer"
chmod 0644 "$output_dir"/doljabi-postgres-backup.*

echo "systemd unit 생성: $output_dir"
