#!/usr/bin/env bash
# 메인 서버 기본 세팅 (인프라 세팅 가이드 1단계 2~5번): 패키지 업데이트, 시간대, 방화벽, swap, Docker
# 사용: sudo bash setup.sh
#   swap 크기를 바꾸고 싶으면: sudo SWAP_SIZE=4G bash setup.sh
# 여러 번 실행해도 괜찮다. 이미 된 것은 건너뛴다.
set -euo pipefail

SWAP_SIZE="${SWAP_SIZE:-4G}"
TARGET_USER="${SUDO_USER:-ubuntu}"

log() { printf '\n== %s\n' "$*"; }

check_env() {
  [ "$(id -u)" -eq 0 ] || { echo "sudo 로 실행하세요: sudo bash $0" >&2; exit 1; }
  # shellcheck disable=SC1091
  . /etc/os-release
  [ "${ID:-}" = "ubuntu" ] || { echo "Ubuntu 전용 스크립트예요 (지금: ${ID:-알 수 없음})" >&2; exit 1; }
  id "$TARGET_USER" >/dev/null 2>&1 || { echo "Docker 그룹에 추가할 사용자가 없어요: $TARGET_USER" >&2; exit 1; }
}

update_packages() {
  log "1. 패키지 업데이트"
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -q
  apt-get upgrade -yq
  apt-get install -yq ca-certificates curl jq ufw
}

set_timezone() {
  log "2. 시간대 Asia/Seoul"
  timedatectl set-timezone Asia/Seoul
  echo "시간대: $(timedatectl show -p Timezone --value)"
}

setup_firewall() {
  log "3. 방화벽(ufw): 22, 80, 443"
  # 22번(SSH)을 먼저 허용한 다음에 켠다. 순서가 바뀌면 SSH 가 끊겨서 서버에 다시 못 들어간다.
  ufw allow 22/tcp
  ufw default deny incoming
  ufw default allow outgoing
  ufw allow 80/tcp
  ufw allow 443/tcp
  ufw --force enable
  ufw status verbose
  # Docker 공개 포트는 ufw 를 우회할 수 있다. DB와 Jenkins는 compose 에서 127.0.0.1 에만 연다.
}

setup_swap() {
  log "4. swap"
  if swapon --show --noheadings | grep -q .; then
    echo "swap 이 이미 있어서 건너뜀"
    swapon --show
    return
  fi
  local mem_kb
  mem_kb=$(awk '/MemTotal/ {print $2}' /proc/meminfo)
  if [ "$mem_kb" -gt $((8 * 1024 * 1024)) ]; then
    echo "RAM 이 8GB 보다 커서 건너뜀"
    return
  fi
  fallocate -l "$SWAP_SIZE" /swapfile
  chmod 600 /swapfile
  mkswap /swapfile
  swapon /swapfile
  grep -q '^/swapfile ' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
  # 메모리가 정말 모자랄 때만 swap 을 쓰게 한다 (swap 은 디스크라 느리다)
  echo 'vm.swappiness=10' > /etc/sysctl.d/99-doljabi-swap.conf
  sysctl -p /etc/sysctl.d/99-doljabi-swap.conf
  swapon --show
}

install_docker_packages() {
  log "5. Docker 설치 (공식 apt 저장소, snap 버전은 쓰지 않음)"
  if command -v snap >/dev/null 2>&1 && snap list docker >/dev/null 2>&1; then
    echo "snap 으로 설치된 docker 가 있어요. 'sudo snap remove docker' 후 다시 실행하세요" >&2
    exit 1
  fi
  if dpkg -s docker-ce >/dev/null 2>&1; then
    echo "docker-ce 가 이미 설치돼 있어서 건너뜀"
    return
  fi
  # Ubuntu 기본 저장소의 옛 패키지와 섞이지 않게 먼저 지운다 (없으면 그냥 넘어감)
  for pkg in docker.io docker-doc docker-compose docker-compose-v2 podman-docker containerd runc; do
    apt-get remove -yq "$pkg" >/dev/null 2>&1 || true
  done
  install -m 0755 -d /etc/apt/keyrings
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  chmod a+r /etc/apt/keyrings/docker.asc
  # shellcheck disable=SC1091
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}") stable" \
    > /etc/apt/sources.list.d/docker.list
  apt-get update -q
  apt-get install -yq docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
}

configure_docker() {
  log "6. Docker 설정"
  # 컨테이너 로그가 디스크를 채우지 않게 파일 하나 10MB, 3개까지만 남긴다
  mkdir -p /etc/docker
  if [ -s /etc/docker/daemon.json ]; then
    local daemon_tmp
    daemon_tmp=$(mktemp)
    if ! jq '. + {"log-driver": "json-file", "log-opts": ((.["log-opts"] // {}) + {"max-size": "10m", "max-file": "3"})}' \
      /etc/docker/daemon.json > "$daemon_tmp"; then
      rm -f "$daemon_tmp"
      echo "/etc/docker/daemon.json 이 올바른 JSON 이 아니라 Docker 설정을 바꾸지 않았어요" >&2
      exit 1
    fi
    if ! cmp -s "$daemon_tmp" /etc/docker/daemon.json; then
      cp /etc/docker/daemon.json "/etc/docker/daemon.json.bak.$(date +%Y%m%d%H%M%S)"
      install -m 0644 "$daemon_tmp" /etc/docker/daemon.json
    fi
    rm -f "$daemon_tmp"
  else
    cat > /etc/docker/daemon.json <<'EOF'
{
  "log-driver": "json-file",
  "log-opts": { "max-size": "10m", "max-file": "3" }
}
EOF
  fi
  systemctl enable docker
  systemctl restart docker
  # sudo 없이 docker 를 쓰게 한다 (다시 접속해야 적용됨)
  usermod -aG docker "$TARGET_USER"
}

verify() {
  log "확인"
  if docker run --rm hello-world | grep -q "Hello from Docker"; then
    echo "✓ docker run hello-world 성공"
  else
    echo "✗ docker run hello-world 실패" >&2
    exit 1
  fi
  echo "✓ 시간대: $(timedatectl show -p Timezone --value)"
  echo "✓ 방화벽 허용 포트:"
  ufw status | sed -n '/^To/,$p'
  echo "✓ swap:"
  swapon --show || true
  echo
  echo "끝. ${TARGET_USER} 가 sudo 없이 docker 를 쓰려면 SSH 를 끊고 다시 접속하세요."
}

main() {
  check_env
  update_packages
  set_timezone
  setup_firewall
  setup_swap
  install_docker_packages
  configure_docker
  verify
}

# source 로 불러오면 함수만 정의하고 실행하지 않는다 (부분 시험용)
if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  main "$@"
fi
