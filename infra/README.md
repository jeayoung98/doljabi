# infra

서버 설정 파일

- 담당: 정유진
- 들어갈 것: docker-compose, Nginx 설정, Jenkins 이미지(Dockerfile), 백업 스크립트, `.env.example`
- 브랜치: `infra/<type>/S15P31A203-{번호}-{설명}` → `master`로 바로 MR

> 실제 비밀 값이 든 `.env`는 올리지 않아요. 변수 이름만 `.env.example`에 적어요.

| 경로 | 내용 |
|---|---|
| [SECRETS.md](SECRETS.md) | 환경변수·시크릿 이름과 보관 위치 목록 |
| [server/.env.example](server/.env.example) | 메인 서버 `.env` 예시 (이름만) |
