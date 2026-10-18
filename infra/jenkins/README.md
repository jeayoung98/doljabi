# Jenkins

메인 서버에서 도는 Jenkins 예요. `android/jenkins`, `backend/jenkins`, `ai/jenkins` 브랜치에 머지되면 빌드·배포를 맡아요.

## 이미지에 들어 있는 것

| 구성 | 내용 |
|---|---|
| 기반 | `jenkins/jenkins:lts-jdk21` (Jenkins LTS + JDK 21) |
| docker CLI + compose | BE·AI 이미지를 빌드·실행할 때 사용. Docker 엔진은 서버 것을 `docker.sock` 으로 빌려 써요 |
| Android SDK | command-line tools 23.0, platform-tools, **SDK 라이선스 동의 완료**. platforms·build-tools 는 첫 앱 빌드 때 Gradle 이 받아요 |
| 플러그인 | [plugins.txt](plugins.txt): Git, GitLab, Pipeline, Docker Pipeline, Credentials Binding, SSH Agent |

메인 서버(x86_64)용이에요. Android SDK 빌드 도구는 ARM 리눅스를 지원하지 않아요.

## 서버에 처음 띄우기

```bash
cd ~/S15P31A203/infra/jenkins        # 서버에 clone 한 레포 위치
cp .env.example .env
getent group docker | cut -d: -f3    # 나온 숫자를 .env 의 DOCKER_GID 에 적기
docker compose up -d --build
docker compose logs -f               # "Jenkins is fully up and running" 이 보이면 Ctrl+C
```

1. 브라우저에서 `http://<서버 주소>:9090` 접속
2. 첫 화면이 묻는 초기 비밀번호 확인:
   ```bash
   docker compose exec jenkins cat /var/jenkins_home/secrets/initialAdminPassword
   ```
3. 플러그인 설치 화면은 "Install suggested plugins"
4. 관리자 계정을 만들어요. 비밀번호는 강하게, 보관 방법은 `infra/SECRETS.md` 의 "정할 것"을 따라요.

## 그다음 할 일

- Credentials 등록: 목록과 ID 는 `infra/SECRETS.md` §2
- GitLab 웹훅 연결과 파트별 Jenkinsfile: S15P31A203-34 의 다음 하위 작업에서 해요

## 알아둘 것

| 항목 | 내용 |
|---|---|
| 포트 | `9090` (Jenkins 기본 8080 을 바꿔서 열어요. 서버 ufw 에서 9090 을 열어야 해요) |
| 데이터 | `jenkins-home` 볼륨에 남아요. `docker compose down` 은 괜찮고, `down -v` 는 설정·빌드 기록이 다 지워져요 |
| Android SDK | `android-sdk` 볼륨에 남아서, Gradle 이 받은 platforms 를 컨테이너를 다시 만들어도 다시 받지 않아요 |
| docker.sock | 컨테이너가 서버 Docker 를 쓸 수 있다는 건 Jenkins 관리자가 서버를 다룰 수 있다는 뜻이에요. Jenkins 계정은 팀원만 쓰고 비밀번호를 강하게 둬요 |

## 노트북에서 시험해 보기

Docker Desktop 에서도 똑같이 돌아요. `.env` 의 `DOCKER_GID` 만 노트북 값으로 넣어요.
Windows Docker Desktop 에서 확인했을 때는 `0` 이었어요. 확인 명령 (Git Bash):

```bash
MSYS_NO_PATHCONV=1 docker run --rm -v /var/run/docker.sock:/var/run/docker.sock alpine stat -c %g /var/run/docker.sock
```
