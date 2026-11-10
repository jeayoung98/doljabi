# 로컬 개발 환경

노트북에서 PostgreSQL 16, Redis 8을 띄우는 설정이에요. Docker Desktop이 켜져 있어야 해요.

## 처음 한 번

```bash
cd infra/local
cp .env.example .env
```

## 켜기 / 끄기

```bash
docker compose up -d      # 켜기
docker compose ps         # 상태 확인 (둘 다 healthy면 정상)
docker compose down       # 끄기 (데이터는 남아요)
docker compose down -v    # 끄고 데이터까지 지우기
```

## 접속 정보 (.env.example 기본값 기준)

| 서비스 | 주소 | 계정 |
|---|---|---|
| PostgreSQL | `localhost:5432`, DB `doljabi` | `doljabi` / `local-dev-password` |
| Redis | `localhost:6379` | 비밀번호 `local-dev-password` |

- 포트는 내 노트북(`127.0.0.1`)에서만 열려요.
- 시간대는 `Asia/Seoul`로 맞춰져 있어요.
- 로컬 S3 대용(영상 업로드 테스트용)은 아직 없어요. MinIO 공식 이미지를 받을 수 없어서 빠졌고, 대체 도구는 S3 연결 작업 때 정해요.
