#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
사용: docker-maintenance.sh [--prune]

옵션 없음  디스크, 이미지, 컨테이너 상태와 로그 크기만 출력
--prune    7일 이상 사용되지 않은 dangling 이미지만 삭제

PRUNE_UNTIL 환경 변수로 기본 168h를 바꿀 수 있습니다.
EOF
}

mode=${1:-report}
case "$mode" in
  report) ;;
  --prune) ;;
  --help) usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac
[ "$#" -le 1 ] || { usage >&2; exit 2; }

prune_until=${PRUNE_UNTIL:-168h}
[[ "$prune_until" =~ ^[1-9][0-9]*[hm]$ ]] || {
  echo "PRUNE_UNTIL 형식은 168h 또는 30m처럼 지정하세요" >&2
  exit 1
}
command -v docker >/dev/null 2>&1 || { echo "docker 명령이 없어요" >&2; exit 1; }
docker info >/dev/null

echo "== 루트 디스크"
df -h /

echo
echo "== Docker 디스크"
docker system df

echo
echo "== unhealthy 컨테이너"
docker ps --filter health=unhealthy \
  --format 'table {{.Names}}\t{{.Status}}\t{{.Image}}'

echo
echo "== 재시작 중인 컨테이너"
docker ps --filter status=restarting \
  --format 'table {{.Names}}\t{{.Status}}\t{{.Image}}'

echo
echo "== 컨테이너 로그 파일"
mapfile -t container_ids < <(docker ps -aq)
if [ "${#container_ids[@]}" -eq 0 ]; then
  echo "컨테이너 없음"
else
  # 로그 파일은 root 만 읽을 수 있어서 sudo 없이 돌리면 크기는 못 보고 제한(파일 크기 x 개수)만 보인다 (10/23 서버에서 겪음)
  while IFS='|' read -r name log_path max_size max_file; do
    [ -n "$log_path" ] || continue
    limit="제한 ${max_size:-없음} x ${max_file:-없음}"
    if [ -r "$log_path" ]; then
      printf '%-32s %-6s %s\n' "$name" "$(du -h "$log_path" | cut -f1)" "$limit"
    else
      printf '%-32s %-6s %s\n' "$name" "-" "$limit (크기는 sudo 로 실행하면 보여요)"
    fi
  done < <(docker inspect --format '{{.Name}}|{{.LogPath}}|{{index .HostConfig.LogConfig.Config "max-size"}}|{{index .HostConfig.LogConfig.Config "max-file"}}' "${container_ids[@]}")
fi

if [ "$mode" = "--prune" ]; then
  echo
  echo "== ${prune_until}보다 오래된 dangling 이미지 정리"
  docker image prune --force --filter "until=$prune_until"
  echo
  docker system df
else
  echo
  echo "정리는 하지 않았어요. 확인 뒤 필요하면 --prune으로 다시 실행하세요"
fi
