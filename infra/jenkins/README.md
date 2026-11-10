# Jenkins

메인 서버에서 도는 Jenkins 예요. `master` 에 머지되면 바뀐 파트(앱 APK, BE)를 빌드·배포하고, `develop` 에 머지되면 테스트와 dev 앱을 빌드해요.
10/22 파트별 `*/jenkins` 브랜치를 없애고 공용 `dev` → `master` 로 바꿨고 (S15P31A203-198), 10/25 교과서 깃플로우로 바꾸며 `dev` 가 `develop` 이 됐어요 (S15P31A203-203). `master` 에는 `release/*`·`hotfix/*` 가 머지돼요.

## 이미지에 들어 있는 것

| 구성 | 내용 |
|---|---|
| 기반 | `jenkins/jenkins:lts-jdk21` (Jenkins LTS + JDK 21) |
| docker CLI + buildx + compose | BE·AI 이미지를 빌드·실행할 때 사용. Docker 엔진은 서버 것을 `docker.sock` 으로 빌려 써요 |
| Android SDK | command-line tools 23.0, platform-tools, **SDK 라이선스 동의 완료**. platforms·build-tools 는 첫 앱 빌드 때 Gradle 이 받아요 |
| 플러그인 | [plugins.txt](plugins.txt): Git, GitLab, Pipeline, Docker Pipeline, Credentials Binding, SSH Agent |

메인 서버(x86_64)용이에요. Android SDK 빌드 도구는 ARM 리눅스를 지원하지 않아요.

## 서버에 처음 띄우기

```bash
cd ~/S15P31A203/infra/jenkins        # 서버에 clone 한 레포 위치
cp .env.example .env
getent group docker | cut -d: -f3    # 나온 숫자를 .env 의 DOCKER_GID 에 적기
# .env 의 DEPLOY_DIR 이 이 레포 폴더 절대 경로인지 확인 (기본값 /home/ubuntu/S15P31A203)
docker compose up -d --build
docker compose logs -f               # "Jenkins is fully up and running" 이 보이면 Ctrl+C
```

Jenkins 관리 화면은 인터넷에 직접 열지 않아요. 노트북의 별도 PowerShell에서 SSH 터널을 열고 그 창을 켜 둬요.

```powershell
ssh -i .\키.pem -N -L 9090:127.0.0.1:9090 ubuntu@<도메인>
```

1. 브라우저에서 `http://localhost:9090` 접속
2. 서버에서 첫 화면이 묻는 초기 비밀번호 확인:
   ```bash
   docker compose exec jenkins cat /var/jenkins_home/secrets/initialAdminPassword
   ```
3. 플러그인 설치 화면은 "Install suggested plugins"
4. 관리자 계정을 만들어요. 비밀번호는 강하게, 보관 방법은 `infra/SECRETS.md` 의 "정할 것"을 따라요.

## 그다음 할 일

- Credentials 등록: 목록과 ID 는 `infra/SECRETS.md` §2
- BE 자동 배포 작업 만들기와 GitLab 웹훅 연결: `infra/server/BACKEND.md` 의 자동 배포 절차 (S15P31A203-187)
- 앱 APK 자동 빌드 작업(`android-apk`) 만들기와 GitLab 웹훅 연결: `infra/server/APK.md` (S15P31A203-194)
- GitLab 웹훅은 localhost 에 접근할 수 없어요. Nginx 가 HTTPS 에서 작업별 웹훅 주소(`/project/<작업 이름>`)의 POST 만 Jenkins 로 넘겨요.

## 알아둘 것

| 항목 | 내용 |
|---|---|
| 포트 | 서버의 `127.0.0.1:9090` 에만 열어요. 관리 화면은 SSH 터널을 통해 노트북의 `localhost:9090` 으로 접속해요 |
| 데이터 | `jenkins-home` 볼륨에 남아요. `docker compose down` 은 괜찮고, `down -v` 는 설정·빌드 기록이 다 지워져요 |
| Android SDK | `android-sdk` 볼륨에 남아서, Gradle 이 받은 platforms 를 컨테이너를 다시 만들어도 다시 받지 않아요 |
| docker.sock | 컨테이너가 서버 Docker 를 쓸 수 있다는 건 Jenkins 관리자가 서버를 다룰 수 있다는 뜻이에요. Jenkins 계정은 팀원만 쓰고 비밀번호를 강하게 둬요 |
| APK 폴더 | `APK_DIR`(기본 `/var/www/doljabi/apk`)이 컨테이너 `/srv/apk` 에 연결돼요. Jenkins 가 APK 를 여기 올리고 Nginx 가 `/apk/` 로 공개해요. 서버에서 폴더 소유자를 uid 1000 으로 둬야 Jenkins 가 쓸 수 있어요 |
| 배포 폴더 | `DEPLOY_DIR` 의 레포 폴더가 컨테이너 `/srv/doljabi` 에 읽기 전용으로 연결돼요. 컨테이너의 jenkins 사용자는 uid 1000 이라, 서버 `infra/server/.env`(권한 600)의 소유자 uid 도 1000 이어야 읽을 수 있어요. 서버에서 `id -u ubuntu` 로 확인해요 |

## 노트북에서 시험해 보기

Docker Desktop 에서도 똑같이 돌아요. `.env` 의 `DOCKER_GID` 와 `DEPLOY_DIR`(노트북의 레포 폴더, 예: `C:/S15P31A203`)만 노트북 값으로 넣어요.
Windows Docker Desktop 에서 확인했을 때는 `0` 이었어요. 확인 명령 (Git Bash):

```bash
MSYS_NO_PATHCONV=1 docker run --rm -v /var/run/docker.sock:/var/run/docker.sock alpine stat -c %g /var/run/docker.sock
```
