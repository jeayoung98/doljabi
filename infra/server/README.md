# 메인 서버

메인 서버(SSAFY 기본 EC2, x86)를 받은 날 하는 순서예요. 인프라 세팅 가이드 1단계에 해당해요.

## 서버 받은 날 순서

### 1. 받은 정보 적어두기 (가이드 0-1)

pem 키, 도메인(SSAFY 는 보통 `*.p.ssafy.io`), OS 버전, 사양(CPU·RAM·디스크), sudo 권한, AWS 콘솔 접근 가능 여부, 서버 IP.
AWS 콘솔에 들어갈 수 있으면 보안 그룹에도 22·80·443 이 열려 있는지 봐요. 서버 방화벽(ufw)과 보안 그룹 둘 다 열려 있어야 접속돼요.
Jenkins 9090 포트는 외부에 열지 않고 `127.0.0.1` 에만 바인딩한 뒤 SSH 터널로 접속해요.

### 2. SSH 접속 (Windows PowerShell)

pem 파일은 레포 밖에 두고, 나만 읽을 수 있게 권한을 바꿔야 ssh 가 받아줘요.

```powershell
icacls .\키.pem /inheritance:r
icacls .\키.pem /grant:r "$($env:USERNAME):(R)"
ssh -i .\키.pem ubuntu@<도메인>
```

### 3. 기본 세팅 스크립트 올리고 실행

노트북 레포 폴더에서 스크립트를 서버로 복사하고:

```powershell
scp -i .\키.pem infra\server\setup.sh ubuntu@<도메인>:~/
```

서버에서 실행해요. 패키지 업데이트, 시간대, 방화벽, swap, Docker 를 차례로 하고 마지막에 확인까지 해요.

```bash
sudo bash ~/setup.sh
```

| 단계 | 하는 일 |
|---|---|
| 1 | 패키지 업데이트 |
| 2 | 시간대 `Asia/Seoul` |
| 3 | 방화벽(ufw): 기본 수신 거부, **22번을 먼저 허용한 뒤** 80·443 허용하고 켜기 |
| 4 | swap: RAM 이 8GB 이하이고 swap 이 없으면 4GB 만들기 |
| 5 | Docker: 공식 apt 저장소로 설치 (snap 버전은 쓰지 않음) |
| 6 | Docker 로그 크기 제한(10MB × 3개), ubuntu 를 docker 그룹에 추가 |
| 확인 | `docker run hello-world`, 시간대, 허용 포트, swap 출력 |

swap 크기를 바꾸려면: `sudo SWAP_SIZE=4G bash ~/setup.sh`
여러 번 실행해도 괜찮아요. 이미 된 것은 건너뛰어요.

### 4. 다시 접속해서 확인

docker 그룹은 다시 접속해야 적용돼요.

```bash
exit
ssh -i .\키.pem ubuntu@<도메인>
docker run --rm hello-world      # sudo 없이 되면 끝
```

✅ 1단계 확인: `docker run hello-world` 성공, 새 서버의 ufw 는 22·80·443 허용, 시간대 `Asia/Seoul`.

스크립트는 혹시 서버에 이미 있던 ufw 허용 규칙을 임의로 지우지 않아요. 마지막 출력에 다른 포트가 보이면 용도를 확인한 뒤 사람이 정리해요.

### 실제 서버에서 해 본 결과 (10/22)

- 서버: Ubuntu 24.04.4, x86_64, 4코어, RAM 15GB, 디스크 309GB, AWS 서울 리전(ap-northeast-2). 받았을 때 Docker 없음, 시간대 UTC.
- SSAFY 서버는 **ufw 가 처음부터 켜져 있고 `22`(TCP·UDP)만 열려 있어요** (SSAFY "ufw 포트 설정하기" 안내).
- `setup.sh` 결과: hello-world 성공, 시간대 Asia/Seoul, 80·443 추가. swap 은 RAM 이 8GB 보다 커서 건너뜀(가이드 기준대로라 정상).
- 업데이트 뒤 접속 인사말에 `System restart required` 가 뜨면, 서비스를 올리기 전에 `sudo reboot` 하고 1분 뒤 다시 접속해요.
- **방화벽에 SSH 규칙이 두 개예요:** SSAFY 가 연 `22` 와 `setup.sh` 가 연 `22/tcp`. 하는 일이 같아서 둘 다 그대로 둬요.
  - **절대 둘을 같이 지우지 않아요.** 22번이 막히면 서버에서 잠기고, 우리는 AWS 콘솔이 없어서 스스로 복구할 수 없어요.
  - 나중에 SSH 를 특정 IP 만 허용하는 식으로 좁힐 일이 생기면 순서를 지켜요: ① SSH 창 2~3개를 열어 둔다 → ② 새 규칙을 **먼저** 추가한다 → ③ 새 창으로 접속되는지 확인한다 → ④ 그다음에 `22`·`22/tcp` 를 하나씩 지운다. 한쪽만 지우면 남은 쪽으로 여전히 다 열려 있어요.

## 알아둘 것

- **Docker 가 연 포트는 ufw 를 거치지 않을 수 있어요.** 그래서 밖에 열면 안 되는 포트는 compose 에서 막아요.
  - PostgreSQL·Redis: 포트를 아예 공개하지 않고 내부 네트워크 `doljabi-data` 로만 붙어요 (`infra/server/docker-compose.yml`, DB.md).
  - BE 8080·Jenkins 9090: `127.0.0.1:8080:8080`, `127.0.0.1:9090:8080`처럼 서버 안에서만 열어요.
- 서버에 레포를 clone 하는 방법(GitLab 토큰)은 2단계 Jenkins 를 띄울 때 정해요. 위치는 `/home/ubuntu/S15P31A203` 으로 해요 (DB.md 명령과 Jenkins `DEPLOY_DIR` 기본값이 이 폴더를 써요).
- `.env`, pem 같은 비밀 파일은 서버에만 두고 레포에 올리지 않아요.
