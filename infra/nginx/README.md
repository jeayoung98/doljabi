# Nginx + HTTPS

메인 서버에서 Nginx를 호스트에 직접 설치하고, 외부 요청을 Spring Boot와 APK 파일로 연결하는 설정이에요.
서버와 도메인을 받기 전에도 설정을 검토할 수 있도록 도메인만 치환하는 템플릿으로 관리해요.
기준 문서는 [인프라 세팅 가이드](https://app.notion.com/p/3fc239a7dca780ee9c9ef223a2993d5e)의 4단계예요.

## 공개 범위

| 외부 경로 | 내부 대상 | 공개 여부 |
|---|---|---|
| `/api/` | `127.0.0.1:8080` Spring Boot | HTTPS로 공개 |
| `/apk/` | `/var/www/doljabi/apk/` | HTTPS로 공개 |
| `/project/backend-deploy` (정확히 이 주소, POST만) | `127.0.0.1:9090` Jenkins 웹훅 | HTTPS로 공개. GitLab 웹훅 전용, 비밀 토큰은 Jenkins 작업 설정이 검사 |
| `/project/android-apk` (정확히 이 주소, POST만) | `127.0.0.1:9090` Jenkins 웹훅 | 위와 같음. 앱 APK 자동 빌드용 (S15P31A203-194) |
| Jenkins 관리 화면 | `127.0.0.1:9090` | 공개하지 않음. SSH 터널만 사용 |
| PostgreSQL·Redis | Docker 내부 네트워크 | 공개하지 않음 |

`proxy_pass` 뒤에 `/`를 붙이지 않았기 때문에 `/api/actuator/health`는 Spring에도 같은 경로로 전달돼요.

## 서버 전에 검사

Git Bash 또는 Linux에서 실행해요.

```bash
bash infra/nginx/check-config.sh
```

이 검사는 도메인 치환, `/api/`·`/apk/` 경로, HTTPS 리다이렉트, 외부 공개 금지 포트(5432·6379)가 템플릿에 없는지를 확인해요.
Jenkins 포트(9090)는 HTTPS의 `location = /project/<작업 이름>` 안에서 POST만 허용할 때만 통과해요.
실제 Nginx 문법 검사는 서버에서 `nginx -t`로 다시 해야 해요.

## 서버에서 적용

아래의 `DOMAIN`과 `EMAIL`은 실제 값을 사람이 직접 넣어요. 비밀값은 아니지만 환경마다 달라서 레포에 고정하지 않아요.

```bash
DOMAIN=example.p.ssafy.io
EMAIL=team@example.com
```

### 1. 설치와 디렉터리 준비

```bash
sudo apt-get update
sudo apt-get install -y nginx certbot
sudo install -d -m 0755 /var/www/certbot /var/www/doljabi/apk
```

AWS 보안 그룹과 ufw에는 80·443만 추가로 열어요. Jenkins 9090은 열지 않아요.

### 2. 인증서 발급용 HTTP 설정

레포 루트에서 실행해요.

```bash
bash infra/nginx/render-config.sh http "$DOMAIN" /tmp/doljabi.conf
sudo install -m 0644 /tmp/doljabi.conf /etc/nginx/sites-available/doljabi.conf
sudo ln -sfn /etc/nginx/sites-available/doljabi.conf /etc/nginx/sites-enabled/doljabi.conf
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t
sudo systemctl reload nginx
```

HTTP 설정은 ACME challenge만 제공하고 나머지는 404로 막아요. 인증서를 받기 전에 API를 평문으로 공개하지 않아요.

### 3. Let's Encrypt 인증서 발급

먼저 DNS의 A 레코드가 메인 서버 공인 IP를 가리키는지 확인해요.

```bash
sudo certbot certonly --webroot \
  --webroot-path /var/www/certbot \
  --domain "$DOMAIN" \
  --email "$EMAIL" \
  --agree-tos \
  --no-eff-email
```

### 4. HTTPS 설정으로 전환

```bash
bash infra/nginx/render-config.sh https "$DOMAIN" /tmp/doljabi.conf
sudo cp -a /etc/nginx/sites-available/doljabi.conf "/etc/nginx/sites-available/doljabi.conf.bak.$(date +%Y%m%d%H%M%S)"
sudo install -m 0644 /tmp/doljabi.conf /etc/nginx/sites-available/doljabi.conf
sudo nginx -t
sudo systemctl reload nginx
sudo certbot renew --dry-run
```

`nginx -t`가 실패하면 reload하지 말고, 방금 만든 백업 파일을 원래 경로로 복원한 뒤 다시 검사해요.

### 5. 확인

Spring Boot가 실행된 뒤 확인해요.

```bash
curl -I "http://$DOMAIN/api/actuator/health"       # 301 기대
curl -fsS "https://$DOMAIN/api/actuator/health"   # UP 기대
curl -I "https://$DOMAIN/apk/latest.apk"           # APK를 올린 뒤 200 기대
sudo ss -lntp | grep -E ':(80|443|8080|9090)\\b'
```

8080과 9090은 `127.0.0.1`에만 떠 있어야 해요. 외부 네트워크에서도 8080·9090 접속이 막히는지 확인해요.

## APK 갱신

보통은 `android/jenkins`에 머지하면 Jenkins가 이 폴더에 `latest.apk`와 `doljabi-<빌드 번호>.apk`를 올려요 ([../server/APK.md](../server/APK.md)). 그러려면 폴더 소유자가 Jenkins(uid 1000)여야 해요.

```bash
sudo chown 1000:1000 /var/www/doljabi/apk
```

Jenkins를 못 쓸 때만 손으로 올려요. 임시 이름으로 올린 뒤 같은 파일시스템에서 원자적으로 교체해서, 다운로드 중인 파일이 반쯤 바뀌는 것을 막아요.

```bash
sudo install -o root -g root -m 0644 app-release.apk /var/www/doljabi/apk/latest.apk.new
sudo mv /var/www/doljabi/apk/latest.apk.new /var/www/doljabi/apk/latest.apk
```

## 로그와 롤백

```bash
sudo tail -f /var/log/nginx/access.log /var/log/nginx/error.log
sudo ls -1t /etc/nginx/sites-available/doljabi.conf.bak.*
sudo cp -a /etc/nginx/sites-available/doljabi.conf.bak.YYYYMMDDHHMMSS /etc/nginx/sites-available/doljabi.conf
sudo nginx -t && sudo systemctl reload nginx
```

HSTS는 잘못 켜면 브라우저가 일정 기간 HTTP로 돌아가지 못하므로 최초 배포 검증 뒤 별도 결정으로 추가해요.
