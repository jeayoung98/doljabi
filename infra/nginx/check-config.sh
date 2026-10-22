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

if grep -R -nE '(^|[^0-9])(5432|6379)([^0-9]|$)' "$script_dir" --include='*.template'; then
  echo "외부 공개 금지 포트가 Nginx 템플릿에 들어 있어요" >&2
  exit 1
fi

# Jenkins(9090)는 HTTPS 의 웹훅 주소(location = /project/<작업 이름>)에서 POST 로만 넘길 수 있다 (S15P31A203-187)
grep -q 'location = /project/backend-deploy {' "$tmp_dir/https.conf" || {
  echo "BE 배포 웹훅 주소(location = /project/backend-deploy)가 없어요" >&2
  exit 1
}
grep -q 'location = /project/android-apk {' "$tmp_dir/https.conf" || {
  echo "앱 APK 빌드 웹훅 주소(location = /project/android-apk)가 없어요" >&2
  exit 1
}
if grep -nE '(^|[^0-9])9090([^0-9]|$)' "$tmp_dir/http.conf"; then
  echo "HTTP(80) 설정에 Jenkins 포트가 들어 있어요" >&2
  exit 1
fi
if grep -nE '(^|[^0-9])9090([^0-9]|$)' "$tmp_dir/https.conf" | grep -vE 'proxy_pass http://127\.0\.0\.1:9090;$'; then
  echo "Jenkins 포트는 웹훅 proxy_pass 로만 쓸 수 있어요" >&2
  exit 1
fi
if ! awk '
  /^[[:space:]]*location / { loc = $0; post_only = 0 }
  /limit_except POST/ { post_only = 1 }
  /proxy_pass http:\/\/127\.0\.0\.1:9090;/ {
    if (loc !~ /location = \/project\/[A-Za-z0-9_-]+ \{/ || !post_only) { print "허용되지 않은 위치: " loc; bad = 1 }
  }
  END { exit bad }
' "$tmp_dir/https.conf" >&2; then
  echo "Jenkins 로 넘기는 location 은 정확히 일치하는 /project/<작업 이름> 이고 POST 만 허용해야 해요" >&2
  exit 1
fi

# 접속 기록에 주소 뒤 ?(쿼리)가 남지 않아야 한다. 근처 암장 찾기가 위치를 쿼리로 받는다 (S15P31A203-72)
for conf in "$tmp_dir/http.conf" "$tmp_dir/https.conf"; do
  name=$(basename "$conf")
  grep -q '^log_format doljabi_noquery ' "$conf" || {
    echo "쿼리를 빼는 접속 기록 형식(log_format doljabi_noquery)이 없어요: $name" >&2
    exit 1
  }
  if grep '^log_format ' "$conf" | grep -qE '\$(request|request_uri|args|query_string|arg_[A-Za-z0-9_]+|http_referer)([^A-Za-z0-9_]|$)'; then
    echo "접속 기록 형식에 쿼리가 들어가는 변수가 있어요: $name" >&2
    exit 1
  fi
  servers=$(grep -c '^server {' "$conf")
  logs=$(grep -c '^    access_log /var/log/nginx/access.log doljabi_noquery;$' "$conf")
  [ "$servers" -eq "$logs" ] || {
    echo "server 블록마다 access_log ... doljabi_noquery 가 있어야 해요: $name" >&2
    exit 1
  }
done

if grep -R -n '__[A-Z][A-Z_]*__' "$tmp_dir"; then
  echo "치환되지 않은 값이 렌더링 결과에 남아 있어요" >&2
  exit 1
fi

if bash "$script_dir/render-config.sh" https 'bad;domain.example' >/dev/null 2>&1; then
  echo "위험한 도메인 문자열을 허용했어요" >&2
  exit 1
fi

echo "Nginx 템플릿 정적 검사 통과"
