# 돌잡이 — 저장소 공통 가이드라인

이 파일은 **저장소 전체에 적용되는 규칙**이다. Claude Code 등 어떤 에이전트로 작업하든
파트를 가리지 않고 여기부터 읽는다. 파트별 상세 규칙은 각 폴더의 문서를 따른다.

| 범위 | 문서 |
| --- | --- |
| 저장소 전체 (이 파일) | 파트 소유권 · 브랜치·커밋 · 명세 동기화 · 계약 · 검증 · 비밀 정보 |
| 프로젝트 개요·기술 스택 | [README.md](README.md) |
| **Jira-first 워크플로우 (이슈·브랜치·커밋 강제)** | [.claude/rules/jira-workflow.md](.claude/rules/jira-workflow.md) (돌잡이 Jira 키트 설치 시 생김) |
| 강제 훅 | [.claude/hooks/](.claude/hooks/) · 설정값 [.claude/jira-config.json](.claude/jira-config.json) (키트 설치 시) |
| 커밋 메시지 | 노션 [02. 깃 커밋 컨벤션](https://app.notion.com/p/3f8239a7dca78053986cee51455f8079) |
| 브랜치 | 노션 [03. 깃 브랜치 컨벤션](https://app.notion.com/p/3f8239a7dca78010929bd2e4f46f4a11) |
| Jira 운영 규칙 (키트 없이 작업할 때) | 노션 [01. 지라 이슈 생성 md 파일](https://app.notion.com/p/3f8239a7dca780d09509ffe6fd893f11) 두 번째 토글 |
| MR 양식 | [.gitlab/merge_request_templates/Default.md](.gitlab/merge_request_templates/Default.md) |
| 파트별 | [android/](android/README.md) · [backend/](backend/README.md) · [ai/](ai/README.md) · [infra/](infra/README.md) · [docs/](docs/README.md) |

---

## 1. 파트 소유권 — 남의 폴더를 고치지 않는다

각 최상위 폴더에는 담당 파트가 있다. **자기 파트 밖의 파일은 읽기만 하고 고치지 않는다.**

| 폴더 | 담당 | 다른 파트가 할 수 있는 것 |
| --- | --- | --- |
| `android/` | Android (박지원, 정유진, 윤주하) | 읽기만 |
| `backend/` | Backend (윤주하) | 읽기만 |
| `ai/` | AI (김효정, 박준서, 정재영) | 읽기만 |
| `infra/` | Infra (정유진) | 읽기만 |
| `*/Jenkinsfile` `*/Dockerfile` | Infra | 읽기만 |
| `docs/` | 공통 | 관련 파트가 수정 가능 |
| 저장소 루트 (`CLAUDE.md`, `README.md`, `.gitignore`, `.gitattributes`, `.gitlab/`) | 공통 | 변경 시 팀 공지 |

읽는 것은 언제나 자유다. 오히려 권장한다 — 상대 파트 코드를 봐야 계약이 맞는지 확인할 수 있다.

**남의 파트 파일을 고쳐야 하는 상황이 생기면, 고치지 말고 그 파트에 요청한다.**
답변에 "○○ 파트에 요청 필요" 문단을 만들어 무엇을 왜 바꿔야 하는지 적는다.

예외는 하나뿐이다. **명시적으로 그 파트 담당자가 요청했을 때**만 남의 폴더를 건드린다.
이때도 커밋을 섞지 않고 별도 브랜치·별도 MR로 낸다.

### 왜

- 같은 파일을 두 파트가 동시에 고치면 충돌이 나고, 누가 맞는지 판단할 사람이 없다.
- 배포 파일(`Jenkinsfile`, `Dockerfile`)은 파트 폴더 안에 있지만 **인프라 소유**다.
  빌드 방식이나 산출물 경로를 바꾸고 싶으면 인프라에 요청한다.

---

## 2. 브랜치·커밋 — Jira 이슈 없이 코드를 고치지 않는다

키트를 설치했으면 **절차의 기준은 [.claude/rules/jira-workflow.md](.claude/rules/jira-workflow.md) 다.** 이슈 검색·생성, 브랜치 생성,
"진행 중" 전환, 커밋·MR에 키 넣기까지 그 문서를 따른다. `.claude/hooks/` 가 이를 강제하며 **훅을 우회하지 않는다.**

```
feature/<key>-<desc> ──→ develop (테스트·dev 앱 빌드)
                            │
                     release/<버전> ──→ master (Jenkins 실제 배포, 바뀐 파트만) + 태그 v<버전>
                            └────────→ develop (release 에서 고친 것을 되돌려 받음)
hotfix/<버전> (master 에서 땀) ──→ master + 태그, 그리고 develop

배포 단계마다 release 를 딴다: 1차 10/30 0.1.0, 2차 11/6 0.2.0, 3차 11/11 0.3.0, 최종 제출 1.0.0.
```

- 10/25 교과서 깃플로우로 바꿨다 (S15P31A203-203, 노션 03). GitLab 기본 브랜치는 `develop` 이다. 그전(10/22~)은 공용 `dev` → `master` 였다.
- 모든 파트(infra 포함)가 같은 길로 간다. `master` 로 가는 브랜치는 `release/*`·`hotfix/*` 뿐이다. 급한 서버 설정은 hotfix 로 보낸다.

**커밋·브랜치 생성·push·MR 작성 전에 매번 확인한다.**

- 현재 브랜치가 `master`, `develop` 이면 **직접 커밋·push 금지.** 작업 브랜치를 먼저 만든다.
  옛 `dev` 는 지울 브랜치라 머지하지 않는다. 거기 머지하면 `develop` 에 안 들어간다.
- 작업 브랜치는 `feature/S15P31A203-<번호>-<desc>` 이고 Jira 이슈 키가 필수다. 파트·종류는 이름에 넣지 않는다 (Jira 라벨로 구분).
  키트가 있으면 `bash .claude/hooks/new-branch.sh feature <KEY> <desc>` 로 만든다.
  키트가 아직 옛 형식이면 `git switch -c feature/<KEY>-<desc> origin/develop` 로 직접 딴다.
- `release/<버전>`·`hotfix/<버전>` 은 이름에 버전만 쓴다. 배포·급한 수정마다 Jira 작업을 하나 만들고 그 키를 커밋·MR 제목에 넣는다.
  둘 다 `master` 와 `develop`(hotfix 는 release 가 열려 있으면 그 release) 두 곳에 머지한 뒤 지운다.
- 커밋 제목은 키로 시작한다: `S15P31A203-72 feat: 신체 프로필 저장 API`
  - type: `feat` `fix` `docs` `style` `refactor` `test` `chore` `config` (소문자, 콜론은 type 에 바로 붙임)
  - 본문은 무엇을, 왜 바꿨는지. 꼬리말은 제목 이슈 말고 관련 이슈가 더 있을 때만: `Ref: S15P31A203-29`
  - **`Co-Authored-By` 같은 트레일러는 넣지 않는다.** 에이전트가 기본으로 붙이더라도 뺀다.
- MR 제목은 `[S15P31A203-72] 신체 프로필 저장 API`, 본문은 MR 양식을 채운다. 머지하면 작업 브랜치는 지운다.
- 하나의 브랜치·MR = 하나의 이슈. 관련 없는 작업을 섞지 않는다.
- Jira 접근은 키트의 JAM MCP(`jira_search` / `jira_context` / `jira_full` / `jira_write_*`)를 먼저 쓴다.
  키트가 없으면 노션 01 두 번째 토글 규칙을 따른다 (Claude 계정이 팀 공용이라 사용자 이름부터 확인). Issue Key 를 지어내지 않는다.
- 이슈가 필요 없는 요청: 코드 설명·읽기·구조 분석·질문 답변·`git status/log/diff/fetch`,
  그리고 로컬 설정인 `.claude/` · `.mcp.json` 수정.

---

## 3. 명세는 모든 파트가 같은 문서를 본다

기준 문서는 요구사항 정의서, 기능 명세서, API 명세서, ERD 다. 지금은 노션에 있고, 레포로 옮기면 이 절에 경로를 적는다.
앱·BE·AI 모두 같은 문서의 항목으로 이야기한다.

### 코드를 쓰기 전에

1. 기능 명세서에서 해당 항목을 찾아 설명대로 구현한다.
2. 요청이 명세와 다르거나 명세에 없으면 **바로 구현하지 않는다.** 어느 항목과 어떻게 다른지 짚어
   요청자에게 더블체크하고, "명세와 다르므로 팀 상의가 필요하다"고 분명히 말한다.
3. 상대 파트의 계약(API 응답, 필드, 모델 입출력)이 걸린 기능이면 상대 파트 코드를 **읽어서** 실제
   구현과 맞는지 확인한다. 문서보다 배포된 코드가 최신일 수 있다.

### 명세가 바뀌어야 할 때 — 상대 파트에 알린다

**한쪽만 바꾸고 끝내지 않는다.** 명세 변경은 반드시 반대편에 영향을 준다.

| 어디서 시작됐나 | 해야 할 일 |
| --- | --- |
| **BE가 바꿨다** (API 경로·응답 필드·에러 코드·정렬 기준 등) | BE 담당은 API 명세서를 갱신하고, **앱에 "이 항목이 바뀌었으니 화면을 맞춰달라"고 알린다** |
| **앱이 필요해졌다** (화면에 필요한 필드·새 API 등) | 앱 담당은 **BE에 "이 기능이 필요하니 API를 맞춰달라"고 알린다.** 없는 필드를 있는 척 구현하지 않는다 |
| **AI가 바꿨다** (모델 입출력·추천 API 형식·판정 기준 등) | AI 담당은 명세를 갱신하고, 폰에서 도는 모델이면 **앱에**, 서버 API 면 **BE에** 알린다 |
| **Infra가 바꿨다** (환경변수 이름·포트·서버 주소·빌드 방식) | 인프라 담당은 `.env.example`·infra 문서를 갱신하고 **해당 파트에 알린다** |

에이전트가 이 상황을 감지하면 **작업을 마친 뒤 답변에 반드시 따로 짚어 알린다.** 조용히 넘어가지 않는다.

```text
상대 파트에 알려야 할 점
- [BE] 등반 기록 응답에 thumbnailUrl 이 없음 → 기록 목록 화면에 썸네일을 띄우려면 필요
- [앱] 에러 코드가 명세의 VALIDATION_ERROR 가 아니라 INVALID_INPUT 으로 구현됨 → 앱 에러 처리 수정 필요
```

### 명세 문서 자체를 고칠 때

문서 담당자에게 **항목 하나씩** 확인을 받은 뒤 반영한다. 확인 전 제안은 따로 표시해 두고 본문을 바꾸지 않는다.

---

## 4. 계약(Contract)이 걸린 것들

파트 경계를 넘는 것들이다. 한쪽이 바꾸면 **반드시** 반대편이 깨진다. 바꾸기 전에 상대에게 알린다.

| 계약 | 맞춰야 하는 곳 | 영향 |
| --- | --- | --- |
| 앱 ↔ BE API (경로·요청·응답·에러 코드) | API 명세서 ↔ BE 컨트롤러 ↔ 앱 Retrofit 인터페이스 | 해당 화면 |
| 인증 방식 (JWT 또는 Redis 세션, 미정) | BE 보안 설정 ↔ 앱 로그인·토큰 처리 | 로그인 전체 |
| BE ↔ AI API (추천 등 요청·응답) | BE 호출 코드 ↔ AI FastAPI 라우터 | AI 기능 전체 |
| 폰에서 도는 모델의 입출력 (입력 크기·출력 형식·키포인트·클래스 정의) | AI 모델 변환 결과 ↔ 앱 LiteRT·MediaPipe 코드 | 포즈·홀드 인식 |
| DB 스키마 | ERD ↔ BE 엔티티 | 데이터 전반 |
| 환경변수 이름 | `.env.example` ↔ BE·AI 설정 ↔ Jenkins Credentials | 배포 |
| applicationId · 앱 서명 변수(`KEYSTORE_*`) | 앱 `build.gradle` ↔ Jenkins ↔ Google OAuth | APK · Google 로그인 |
| 빌드 산출물 경로 · 실행 포트 | 각 파트 빌드 설정 ↔ `*/Jenkinsfile` · `*/Dockerfile` · compose · Nginx | 배포 |

---

## 5. 검증 없이 완료라고 하지 않는다

- 확인할 수 없는 항목을 성공했다고 단정하지 않는다.
- 테스트가 실패하면 실패했다고 그대로 말한다.
- 건너뛴 단계가 있으면 무엇을 왜 건너뛰었는지 밝힌다.

| 파트 | 최소 검증 |
| --- | --- |
| Android | `./gradlew lint` · `./gradlew test` · `./gradlew assembleDebug` |
| Backend | `./gradlew test` · `./gradlew build` |
| AI | 테스트 도구가 정해지면 추가 |
| Infra | `docker compose config` · `docker compose up -d` 후 healthy 확인 |

프로젝트가 초기화되면 각 파트가 이 표를 실제로 쓰는 명령으로 고친다.
이 명령을 `<part>/scripts/commit-gate.sh` 로 만들어 두면, Jira 키트를 설치한 사람의 Claude 는 그 파트를 커밋하기 전에 자동으로 돌리고 실패하면 커밋하지 않는다.

---

## 6. 확인하지 않은 것을 사실처럼 말하지 않는다

§5 가 "다 했다고 하지 마라" 면, 이건 **"그런 것 같다를 그렇다고 하지 마라"** 다.
확인 안 된 내용을 사실처럼 전달하면 받은 사람이 그걸 믿고 움직이고, 나중에 취소 연락까지 해야 한다.

### 남의 파트 파일은 원격 develop·master 에서 읽는다

**작업 브랜치의 작업 트리에 있는 남의 파트 파일은 거의 항상 낡았다.**
`feature/*` 브랜치의 `backend/` 는 그 브랜치를 `develop` 에서 딴 시점에 멈춰 있고, 그 사이 다른 파트는 `develop` 에 계속 머지한다.

```bash
# 이렇게 읽는다
git fetch origin
git show origin/develop:backend/build.gradle           # 개발 중인 최신은 develop
git show origin/develop:android/Jenkinsfile
git show origin/master:infra/server/docker-compose.yml # 지금 서버·배포에 쓰이는 것은 master

# 작업 트리에서 읽고 "없다 / 이렇게 돼 있다" 고 단정하지 않는다
cat backend/build.gradle     # ← 낡은 사본일 수 있다
```

**루트 `CLAUDE.md` 와 `*/Jenkinsfile` 도 `develop` 과 `master` 가 다를 수 있다** (다음 release 전까지). 공통 파일이라고 같다고 믿지 않는다.
어느 브랜치 것을 봐야 하는지부터 정하고 읽는다.

### 상대 파트에 묻기 전에 그 파트 코드를 먼저 읽는다

§3 이 이미 "상대 파트 코드를 읽어서 실제 구현과 맞는지 확인한다" 고 정하고 있다.
질문을 보내기 **전에** 그 답이 상대 파트 브랜치의 코드에 이미 있는지 본다. 코드에 있으면 질문이 아니라 기록이다.

### 단정과 추측을 구분해서 말한다

- 재거나 읽어서 확인한 것만 단정한다. 나머지는 **"추측"** 이라고 붙인다.
- 확인한 것을 말할 때는 **무엇을 어디까지 확인했는지 범위를 같이** 말한다.
- 틀린 것을 팀에 이미 전달했으면 **취소 연락까지가 한 세트**다.

**요청자가 "그거 어디서 봤어?" 라고 물으면 파일 경로·브랜치·명령을 댈 수 있어야 한다.**
못 대면 그건 추측이었다는 뜻이다.

---

## 7. 비밀 정보

- `.env`, `*.pem`, `*.key`, `*.jks`, `*.keystore`, `local.properties` 는 커밋하지 않는다 (`.gitignore` 로 막혀 있다).
  필요한 값은 `.env.example` 에 **이름만** 적는다.
- 토큰·비밀번호·키를 커밋, MR, Jira, 노션, MM, 채팅에 붙여넣지 않는다.
- 에이전트는 작업과 상관없는 저장소 밖 파일, 특히 토큰·비밀번호를 적어둔 파일을 열지 않는다.
- 비밀번호·토큰 입력은 사람이 직접 한다. 에이전트가 대신 입력하지 않는다.
