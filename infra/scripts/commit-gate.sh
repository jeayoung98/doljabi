#!/usr/bin/env bash
# infra 커밋 전 검사 (루트 CLAUDE.md §5). exit 0 = 통과, 그 밖 = 실패.
# Jira 키트의 .claude/hooks/commit-gate.sh 가 infra/ 에 바뀐 파일이 있으면 git commit 전에 자동으로 돌린다.
# 손으로 돌릴 때: bash infra/scripts/commit-gate.sh (어느 폴더에서 실행해도 된다)
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1   # infra/
tmp_dir=$(mktemp -d)
trap 'rm -rf "$tmp_dir"' EXIT
failed=()

step() { printf '\n== %s\n' "$1"; }
fail() { failed+=("$1"); echo "실패: $1" >&2; }

step "셸 문법 (bash -n)"
while IFS= read -r script; do
  bash -n "$script" || fail "bash -n $script"
done < <(find . -name '*.sh' -type f | sort)
echo "검사한 파일: $(find . -name '*.sh' -type f | wc -l | tr -d ' ')개"

step "Nginx 템플릿"
bash nginx/check-config.sh || fail "nginx/check-config.sh"

step "운영 스크립트"
bash ops/check-scripts.sh || fail "ops/check-scripts.sh"

step "compose 설정"
if command -v docker >/dev/null 2>&1 && docker compose version >/dev/null 2>&1; then
  # 각 폴더의 docker-compose.yml 을 같은 폴더의 .env.example 값으로 해석해 본다 (Docker 엔진은 안 켜져도 된다)
  for compose in */docker-compose.yml; do
    dir=$(dirname "$compose")
    example="$dir/.env.example"
    [ -f "$example" ] || { fail "$example 없음"; continue; }
    # 비어 있는 비밀 값은 :? 필수 검사에 걸리므로 검사용 값으로만 채운다. 실제 .env 는 건드리지 않는다
    sed -E 's/^([A-Z_]*(PASSWORD|SECRET|KEY)[A-Z_]*)=$/\1=check-only/' "$example" > "$tmp_dir/$dir.env"
    # env_file: .env 를 쓰는 compose 를 위해 검사용 폴더를 프로젝트 폴더로 지정한다
    mkdir -p "$tmp_dir/$dir"
    cp "$tmp_dir/$dir.env" "$tmp_dir/$dir/.env"
    if docker compose -f "$compose" --project-directory "$tmp_dir/$dir" --env-file "$tmp_dir/$dir.env" config --quiet; then
      echo "통과: $compose"
    else
      fail "docker compose config $compose"
    fi
  done
else
  echo "docker CLI 가 없어서 compose 검사는 건너뜀"
fi

echo
if [ ${#failed[@]} -eq 0 ]; then
  echo "infra 검사 통과"
else
  echo "infra 검사 실패 ${#failed[@]}건:" >&2
  printf ' - %s\n' "${failed[@]}" >&2
  exit 1
fi
