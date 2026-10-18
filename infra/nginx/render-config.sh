#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
사용: bash render-config.sh <http|https> <domain> [output]

예:
  bash render-config.sh http  example.p.ssafy.io /tmp/doljabi.conf
  bash render-config.sh https example.p.ssafy.io
EOF
  exit 2
}

[ "$#" -ge 2 ] && [ "$#" -le 3 ] || usage

mode=$1
domain=$2
output=${3:-}
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

case "$mode" in
  http|https) ;;
  *) usage ;;
esac

# 셸 명령이나 Nginx 지시어를 템플릿에 주입하지 못하도록 일반적인 FQDN만 허용한다.
if ! [[ "$domain" =~ ^([A-Za-z0-9]([A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,63}$ ]]; then
  echo "올바른 도메인이 아니에요: $domain" >&2
  exit 1
fi

template="$script_dir/templates/doljabi-${mode}.conf.template"
[ -f "$template" ] || { echo "템플릿이 없어요: $template" >&2; exit 1; }

rendered=$(sed "s/__DOMAIN__/$domain/g" "$template")
if grep -q '__[A-Z][A-Z_]*__' <<<"$rendered"; then
  echo "치환되지 않은 값이 남아 있어요" >&2
  exit 1
fi

if [ -n "$output" ]; then
  output_dir=$(dirname "$output")
  mkdir -p "$output_dir"
  printf '%s\n' "$rendered" > "$output"
  chmod 0644 "$output"
  echo "생성: $output"
else
  printf '%s\n' "$rendered"
fi
