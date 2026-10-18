#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
tmp_dir=$(mktemp -d)
trap 'rm -rf "$tmp_dir"' EXIT

bash "$script_dir/render-config.sh" http test.p.ssafy.io "$tmp_dir/http.conf" >/dev/null
bash "$script_dir/render-config.sh" https test.p.ssafy.io "$tmp_dir/https.conf" >/dev/null

grep -q 'server_name test.p.ssafy.io;' "$tmp_dir/http.conf"
grep -q 'server_name test.p.ssafy.io;' "$tmp_dir/https.conf"
grep -q 'proxy_pass http://127.0.0.1:8080;' "$tmp_dir/https.conf"
grep -q 'location \^~ /apk/' "$tmp_dir/https.conf"
grep -q 'return 301 https://test.p.ssafy.io\$request_uri;' "$tmp_dir/https.conf"

if grep -q 'return 301 https://\$host' "$tmp_dir/https.conf"; then
  echo "요청 Host를 HTTPS 리다이렉트 대상으로 사용하고 있어요" >&2
  exit 1
fi

if grep -R -nE '(^|[^0-9])(9090|5432|6379)([^0-9]|$)' "$script_dir" --include='*.template'; then
  echo "외부 공개 금지 포트가 Nginx 템플릿에 들어 있어요" >&2
  exit 1
fi

if grep -R -n '__[A-Z][A-Z_]*__' "$tmp_dir"; then
  echo "치환되지 않은 값이 렌더링 결과에 남아 있어요" >&2
  exit 1
fi

if bash "$script_dir/render-config.sh" https 'bad;domain.example' >/dev/null 2>&1; then
  echo "위험한 도메인 문자열을 허용했어요" >&2
  exit 1
fi

echo "Nginx 템플릿 정적 검사 통과"
