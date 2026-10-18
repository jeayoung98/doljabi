#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
tmp_dir=$(mktemp -d)
trap 'rm -rf "$tmp_dir"' EXIT

for script in \
  "$script_dir/backup-postgres.sh" \
  "$script_dir/restore-postgres.sh" \
  "$script_dir/docker-maintenance.sh" \
  "$script_dir/render-systemd.sh"; do
  bash -n "$script"
  bash "$script" --help >/dev/null
done

bash "$script_dir/render-systemd.sh" \
  /home/ubuntu/S15P31A203 \
  ubuntu \
  /home/ubuntu/backups/postgres \
  "$tmp_dir/systemd" >/dev/null

grep -q '^User=ubuntu$' "$tmp_dir/systemd/doljabi-postgres-backup.service"
grep -q '^WorkingDirectory=/home/ubuntu/S15P31A203$' "$tmp_dir/systemd/doljabi-postgres-backup.service"
grep -q '^ReadWritePaths=/home/ubuntu/backups/postgres$' "$tmp_dir/systemd/doljabi-postgres-backup.service"
grep -q '^OnCalendar=.*Asia/Seoul$' "$tmp_dir/systemd/doljabi-postgres-backup.timer"

if bash "$script_dir/render-systemd.sh" '/bad path' ubuntu /tmp/backup "$tmp_dir/bad" >/dev/null 2>&1; then
  echo "위험한 systemd 경로를 허용했어요" >&2
  exit 1
fi

if grep -R -nE 'docker (system|image) prune.*(--all|-a)|docker volume prune|compose.*down.*-v' \
  "$script_dir" --include='*.sh' --exclude='check-scripts.sh'; then
  echo "데이터나 사용 중 이미지를 지울 수 있는 정리 명령이 있어요" >&2
  exit 1
fi

if command -v shellcheck >/dev/null 2>&1; then
  shellcheck "$script_dir"/*.sh
  echo "shellcheck 통과"
else
  echo "shellcheck 없음: bash -n과 정적 안전 검사만 수행"
fi

echo "운영 스크립트 정적 검사 통과"
