# infra

서버 설정 파일

- 담당: 정유진
- 브랜치: `infra/<type>/S15P31A203-{번호}-{설명}` → `master`로 바로 MR
- 기준 문서: 노션 [인프라 세팅 가이드](https://app.notion.com/p/3fc239a7dca780ee9c9ef223a2993d5e) (단계별 순서와 진행 상황 표)

> 실제 비밀 값이 든 `.env`는 올리지 않아요. 변수 이름만 `.env.example`에 적어요.

## 목차

| 경로 | 내용 | 가이드 단계 |
|---|---|---|
| [SECRETS.md](SECRETS.md) | 환경변수·시크릿 이름, 보관 위치, Jenkins Credentials 목록 | 0-3 |
| [local/](local/README.md) | 노트북용 PostgreSQL 16·Redis 8 compose (팀원 로컬 개발) | 0-6 |
| [server/README.md](server/README.md) | 메인 서버 받는 날 순서, 기본 세팅 스크립트 `setup.sh` (MR !6, 서버 확인 후 머지) | 1 |
| [server/docker-compose.yml](server/docker-compose.yml) | 메인 서버 compose: PostgreSQL·Redis·BE (`doljabi-server`) | 3·5 |
| [server/.env.example](server/.env.example) | 메인 서버 `.env` 예시 (이름만, dev 서버 전용 줄 포함) | 0-3·5 |
| [server/DB.md](server/DB.md) | 운영 PostgreSQL·Redis 실행·확인·복구 | 3 |
| [server/BACKEND.md](server/BACKEND.md) | BE 컨테이너 실행, 손 배포, Jenkins 자동 배포 연결 | 5·7 |
| [server/APK.md](server/APK.md) | 앱 APK 자동 빌드: Jenkins 작업 `android-apk`, 서버 APK 폴더, 웹훅 | 2 |
| [nginx/](nginx/README.md) | Nginx HTTP·HTTPS 템플릿(`/api/`, `/apk/`, GitLab 웹훅), 적용·롤백 | 4 |
| [ops/](ops/README.md) | PostgreSQL 백업·복구, systemd timer, Docker 디스크·로그 점검 | 8 |
| [scripts/commit-gate.sh](scripts/commit-gate.sh) | infra 커밋 전 검사 (아래) | - |

Jenkins 이미지(`jenkins/`)는 MR !5에 있고, 서버에서 확인한 뒤 master에 들어와요. 앱·BE·AI의 `Dockerfile`·`Jenkinsfile`은 각 파트 폴더에 있지만 인프라 담당이에요 (루트 `CLAUDE.md` §1).

## 커밋 전 검사

```bash
bash infra/scripts/commit-gate.sh
```

| 검사 | 내용 |
|---|---|
| 셸 문법 | `infra/` 안 모든 `*.sh`를 `bash -n` |
| Nginx | `nginx/check-config.sh` (도메인 치환, 공개 금지 포트, 웹훅 경로는 POST만) |
| 운영 스크립트 | `ops/check-scripts.sh` (위험한 정리 명령 금지, systemd 렌더링) |
| compose | 각 폴더의 `docker-compose.yml`을 `.env.example` 값으로 `docker compose config` |

- Jira 키트를 설치했으면 `infra/`에 바뀐 파일이 있을 때 `git commit` 전에 자동으로 돌고, 실패하면 커밋을 막아요.
- compose 검사는 docker CLI가 있어야 해요. Docker Desktop이 꺼져 있어도 돼요(설정 파일만 읽어요). docker CLI가 없으면 그 검사만 건너뛰고 알려줘요.
