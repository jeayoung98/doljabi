# 돌잡이

떨어진 자리에서 나에게 맞는 다음 동작을 알려주는 AI 클라이밍 코치

SSAFY 자율 프로젝트 · 팀 원동던 (A203)

## 폴더 구조

| 폴더 | 내용 | 담당 |
|---|---|---|
| `android/` | 안드로이드 앱 (Kotlin, Jetpack Compose) | 박지원, 정유진, 윤주하 |
| `backend/` | 메인 서버 (Spring Boot) | 윤주하 |
| `ai/` | AI 서버 (FastAPI) | AI 파트 |
| `infra/` | 서버 설정 (docker-compose, Nginx, Jenkins 이미지, 스크립트) | 정유진 |
| `docs/` | 공통 문서 | 전원 |

## 기술 스택

| 구분 | 스택 |
|---|---|
| 앱 | Android (Kotlin, Jetpack Compose), CameraX, LiteRT(TFLite), MediaPipe, Media3, Retrofit, Room, WorkManager |
| 메인 서버 | Java 21, Spring Boot 4.1.1 |
| AI 서버 | FastAPI (모델 라이브러리는 검토 중) |
| DB | PostgreSQL 16, Redis 8 |
| 인프라 | Docker, Nginx, AWS EC2, Jenkins |

## 브랜치

```
master                                   전체 통합 (최종 제출 기준)
<part>/dev                               파트 개발 통합
<part>/jenkins                           파트 배포 (머지하면 Jenkins가 배포)
<part>/<type>/S15P31A203-{번호}-{설명}     작업 브랜치
```

- part: `android` `backend` `ai` `infra` `common`
- 작업 브랜치는 `<part>/dev`에서 따고 `<part>/dev`로 MR해요. `infra`·`common`은 `master`로 바로 MR해요.
- `master`, `*/dev`, `*/jenkins`에는 직접 push하지 않아요.

## 커밋·MR

```
S15P31A203-{번호} type: subject
```

- type: `feat` `fix` `docs` `style` `refactor` `test` `chore` `config`
- MR 제목: `[S15P31A203-{번호}] 내용`

자세한 규칙은 노션의 [02. 깃 커밋 컨벤션](https://app.notion.com/p/3f8239a7dca78053986cee51455f8079), [03. 깃 브랜치 컨벤션](https://app.notion.com/p/3f8239a7dca78010929bd2e4f46f4a11)을 따라요.
