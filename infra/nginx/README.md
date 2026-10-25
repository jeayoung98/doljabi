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

이 검사는 도메인 치환, `/api/`·`/apk/` 경로, HTTPS 리다이렉트, 외부 공개 금지 포트(5432·6379)가 템플릿에 없는지, 접속 기록에 주소 뒤 `?`(쿼리)가 남지 않는지를 확인해요.
Jenkins 포트(9090)는 HTTPS의 `location = /project/<작업 이름>` 안에서 POST만 허용할 때만 통과해요.
실제 Nginx 문법 검사는 서버에서 `nginx -t`로 다시 해야 해요.

## 서버에서 적용

아래의 `DOMAIN`은 실제 값을 사람이 직접 넣어요. 비밀값은 아니지만 환경마다 달라서 레포에 고정하지 않아요.

```bash
DOMAIN=example.p.ssafy.io
```

### 1. 설치와 디렉터리 준비

```bash
sudo apt-get update
sudo apt-get install -y nginx certbot
sudo install -d -m 0755 /var/www/certbot /var/www/doljabi/apk
# APK 폴더는 Jenkins(uid 1000)가 쓴다 (../server/APK.md). 이미 바꿔 뒀어도 다시 해도 돼요
sudo chown 1000:1000 /var/www/doljabi/apk
```

ufw의 80·443은 `infra/server/setup.sh`가 열어 뒀어요 (S15P31A203-67). Jenkins 9090은 열지 않아요.
AWS 보안 그룹은 SSAFY가 관리해서 우리가 직접 볼 수 없어요. 그래서 2번 뒤에 PC에서 접속해 80이 열려 있는지 확인해요.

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

PC(PowerShell)에서 80이 열려 있는지 확인해요. Nginx가 404를 주면 열려 있는 거예요. 시간 초과면 AWS 보안 그룹이 막고 있어서 SSAFY에 문의해야 해요.

```powershell
curl.exe -sI http://<도메인>/
```

### 3. Let's Encrypt 인증서 발급

먼저 DNS가 이 서버를 가리키는지 확인해요. IP는 화면에 찍지 않고 같은지만 봐요.

```bash
[ "$(getent ahostsv4 "$DOMAIN" | awk 'NR==1{print $1}')" = "$(curl -fsS https://checkip.amazonaws.com)" ] \
  && echo "DNS OK" || echo "DNS 가 이 서버를 가리키지 않아요"
```

시험 발급(`--dry-run`, Let's Encrypt 시험 서버)으로 먼저 확인한 뒤 진짜로 받아요. 진짜 서버는 같은 도메인으로 한 시간에 5번 실패하면 한동안 막아요.
이메일은 넣지 않아요. Let's Encrypt가 2025-06-04에 만료 알림 메일을 끝내서 받을 게 없어요. `--register-unsafely-without-email`은 이메일 없이 계정을 만든다는 뜻이에요.

```bash
certbot_args=(certonly --webroot --webroot-path /var/www/certbot --domain "$DOMAIN" --register-unsafely-without-email --agree-tos)
sudo certbot "${certbot_args[@]}" --dry-run
sudo certbot "${certbot_args[@]}"
```

`certonly`는 인증서 파일만 받아요. Nginx는 켜질 때 읽어 둔 인증서를 계속 쓰기 때문에, 자동 갱신으로 파일이 바뀌어도 다시 읽게 하지 않으면 옛 인증서가 만료될 때 HTTPS가 끊겨요.
그래서 갱신될 때마다 Nginx를 다시 읽게 하는 파일을 둬요. certbot은 갱신에 성공하면 이 폴더의 실행 파일을 모두 실행해요.

```bash
sudo install -d -m 0755 /etc/letsencrypt/renewal-hooks/deploy
printf '#!/bin/sh\n# 인증서가 갱신되면 Nginx 가 새 인증서를 읽게 한다 (infra/nginx/README.md, S15P31A203-72)\nsystemctl reload nginx\n' \
  | sudo tee /etc/letsencrypt/renewal-hooks/deploy/reload-nginx >/dev/null
sudo chmod 0755 /etc/letsencrypt/renewal-hooks/deploy/reload-nginx
```

### 4. HTTPS 설정으로 전환

```bash
bash infra/nginx/render-config.sh https "$DOMAIN" /tmp/doljabi.conf
sudo cp -a /etc/nginx/sites-available/doljabi.conf "/etc/nginx/sites-available/doljabi.conf.bak.$(date +%Y%m%d%H%M%S)"
sudo install -m 0644 /tmp/doljabi.conf /etc/nginx/sites-available/doljabi.conf
sudo nginx -t
sudo systemctl reload nginx
sudo certbot renew --dry-run
systemctl list-timers --no-pager certbot.timer # 자동 갱신 타이머가 다음 실행 시각과 함께 보이면 OK
sudo /etc/letsencrypt/renewal-hooks/deploy/reload-nginx && systemctl is-active nginx   # 갱신 후 파일을 직접 실행해 active 확인
```

`nginx -t`가 실패하면 reload하지 말고, 방금 만든 백업 파일을 원래 경로로 복원한 뒤 다시 검사해요.
`renew --dry-run`은 시험 갱신이라 위 갱신 후 파일을 실행하지 않아요. 그래서 파일은 따로 직접 실행해 봐요.

### 5. 확인

```bash
curl -sI "http://$DOMAIN/api/actuator/health" | head -1   # 301 기대
curl -sI "https://$DOMAIN/apk/latest.apk"                  # APK를 올린 뒤 200, content-type application/vnd.android.package-archive 기대
sudo ss -lntp | grep -E ':(80|443|8080|9090)\b'           # 8080·9090은 127.0.0.1 에만
```

`/api/`는 BE가 떠 있느냐에 따라 확인 방법이 달라요.

- BE 전: `curl -sI "https://$DOMAIN/api/actuator/health"`가 502예요. 이어서 `sudo tail -n 1 /var/log/nginx/error.log`에 `upstream: "http://127.0.0.1:8080/api/actuator/health"`가 찍히면 Nginx가 경로 그대로 8080에 넘기는 거예요.
- BE 뒤: `curl -fsS "https://$DOMAIN/api/actuator/health"`가 `UP`이에요 (`../server/BACKEND.md`).

접속 기록에 위치가 안 남는지 확인해요. 마지막 줄에 `/api/v1/gyms/nearby`만 있고 `?`와 숫자가 없으면 OK예요.

```bash
curl -s -o /dev/null "https://$DOMAIN/api/v1/gyms/nearby?latitude=1&longitude=2"
sudo tail -n 1 /var/log/nginx/access.log
grep -E 'daily|rotate' /etc/logrotate.d/nginx   # 하루마다 돌리고 14개 이하로 보관하는지 (개인정보처리방침 2절, 접속 기록 14일)
```

외부 네트워크(PC)에서도 8080·9090 접속이 막히는지 확인해요.

### 실제 서버에 적용한 결과 (10/22, S15P31A203-72)

`k15a203.p.ssafy.io`, Ubuntu 24.04에 apt로 Nginx 1.24.0, certbot 2.9.0을 설치했어요.

| 확인 | 결과 |
|---|---|
| 80 열림 (SSAFY 보안 그룹) | PC에서 `curl.exe -sI http://<도메인>/` → Nginx `404` |
| DNS | `DNS OK` |
| 인증서 | 시험 발급 성공 → 발급, 만료 2027-01-20. `renew --dry-run` 성공, `certbot.timer` 등록, 갱신 후 reload 파일 직접 실행 → `active` |
| HTTP → HTTPS | `301` |
| `/apk/latest.apk` | `200`, `application/vnd.android.package-archive`. 노트북 release APK(versionCode 1)를 손으로 올림. Jenkins 작업(S15P31A203-195)이 생기면 덮어써요 |
| `/api/` | BE 전이라 `502`, 에러 기록 `upstream: "http://127.0.0.1:8080/api/actuator/health"`. `UP` 확인은 BE 서버 적용(INF-8)에서 |
| 접속 기록 | `"GET /api/v1/gyms/nearby HTTP/2.0"` (`?latitude=…` 안 남음), logrotate `daily`·`rotate 14` |
| 포트 | 서버 `ss`: 9090은 `127.0.0.1`만, 8080 없음(BE 전). PC에서 443 열림, 8080·9090 막힘 |
| 브라우저·Jenkins | 브라우저 "연결이 안전함", SSH 터널로 Jenkins 로그인 화면 |

`systemctl list-timers`처럼 결과를 보기 화면(pager)으로 띄우는 명령은 `q`를 누를 때까지 뒤에 붙여넣은 명령이 기다려요. 그래서 위 명령에는 `--no-pager`를 붙였어요.

## APK 갱신

보통은 `master`에 머지되면 Jenkins가 이 폴더에 `latest.apk`와 `doljabi-<빌드 번호>.apk`를 올려요 ([../server/APK.md](../server/APK.md)). `develop`에 머지되면 dev 앱을 `dev/` 하위 폴더(`/apk/dev/latest.apk`)에 올려요. 그러려면 폴더 소유자가 Jenkins(uid 1000)여야 해요.

```bash
sudo chown 1000:1000 /var/www/doljabi/apk
```

Jenkins를 못 쓸 때만 손으로 올려요. 먼저 PC(PowerShell)에서 release 키로 서명한 APK를 서버로 보내요.

```powershell
scp -i <pem 경로> android\app\build\outputs\apk\prod\release\app-prod-release.apk ubuntu@<도메인>:/tmp/app-release.apk
```

서버에서 임시 이름으로 올린 뒤 같은 파일시스템에서 원자적으로 교체해서, 다운로드 중인 파일이 반쯤 바뀌는 것을 막아요.
소유자를 Jenkins(uid 1000)로 둬서 나중에 Jenkins가 그대로 덮어쓰게 해요.

```bash
sudo install -o 1000 -g 1000 -m 0644 /tmp/app-release.apk /var/www/doljabi/apk/latest.apk.new
sudo mv /var/www/doljabi/apk/latest.apk.new /var/www/doljabi/apk/latest.apk
rm /tmp/app-release.apk
```

## 로그와 롤백

접속 기록(`access.log`)은 주소 뒤 `?`(쿼리)와 Referer 를 빼고 적어요 (`log_format doljabi_noquery`). 근처 암장 찾기 API가 위치를 쿼리로 받기 때문이에요 (개인정보처리방침 "위치 저장 안 함").
에러 기록(`error.log`)은 형식을 바꿀 수 없어서, Nginx가 BE에 못 붙은 요청(502 등)은 주소 전체가 남아요. BE가 꺼져 있을 때만 생기고 접속 기록과 같이 정리돼요.

```bash
sudo tail -f /var/log/nginx/access.log /var/log/nginx/error.log
sudo ls -1t /etc/nginx/sites-available/doljabi.conf.bak.*
sudo cp -a /etc/nginx/sites-available/doljabi.conf.bak.YYYYMMDDHHMMSS /etc/nginx/sites-available/doljabi.conf
sudo nginx -t && sudo systemctl reload nginx
```

HSTS는 잘못 켜면 브라우저가 일정 기간 HTTP로 돌아가지 못하므로 최초 배포 검증 뒤 별도 결정으로 추가해요.
