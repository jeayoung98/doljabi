# 앱 APK 자동 빌드

Jenkins 작업 `android-apk` 하나가 `develop`·`master` 머지를 둘 다 받아요 (S15P31A203-194, -195). 파이프라인은 `android/Jenkinsfile`이에요.
- `master` 머지: 배포용 APK(`prodRelease`, release 키)를 만들어 `/apk/latest.apk` 에 올리고 MM 에 "✅ [안드로이드 APK] PROD 빌드 성공" 카드로 알려요 (APK 파일 링크·versionCode).
- `develop` 머지: dev 앱(`devDebug`, `com.doljabi.app.dev`, 공용 debug 키, 서버 주소는 메인 서버)을 만들어 `/apk/dev/latest.apk` 에 올리고 MM 에 "✅ [안드로이드 APK] DEV 빌드 성공" 카드로 알려요.
- 이번 머지로 `android/` 가 안 바뀌었으면 아무것도 안 해요(알림도 없음). 다시 돌리려면 GitLab 웹훅 Test(기본 브랜치 develop)를 써요. Build Now·다시 실행(Replay)은 웹훅이 주는 브랜치 이름이 없어서 코드 받기에서 실패해요.

서버를 받기 전에 노트북 Jenkins로 master 쪽을 확인했고(10/21), 10/22 공용 `dev` 브랜치 구조(S15P31A203-198)에 맞춰 dev 쪽과 "바뀐 파트만"을 넣었어요 (S15P31A203-195). 10/25 깃플로우로 바꾸며 `dev` 가 `develop` 이 됐어요 (S15P31A203-203).

## 흐름

```text
develop·master 머지 → GitLab 웹훅 → https://<도메인>/project/android-apk (Nginx, POST만) → Jenkins android-apk
→ 이번 머지(첫 부모와 비교)로 android/ 가 바뀌었나? 아니면 끝
→ master: ./gradlew testProdDebugUnitTest → assembleProdRelease (release 키, versionCode = Jenkins 빌드 번호)
          → apksigner 로 서명 확인 (서명이 없거나 debug 키면 실패)
          → /srv/apk (= 서버 /var/www/doljabi/apk) 에 doljabi-<빌드 번호>.apk 와 latest.apk   (최근 10개 유지)
          → MM 카드 "✅ [안드로이드 APK] PROD 빌드 성공" (APK 파일·최신 APK 링크·versionCode)
→ develop: ./gradlew testDevDebugUnitTest → assembleDevDebug (공용 debug 키, DEV_API_BASE_URL = 메인 서버)
          → apksigner 로 공용 debug 키(SHA-1 A1:E1:…:ED:EB)인지 확인
          → /srv/apk/dev 에 doljabi-dev-<빌드 번호>.apk 와 latest.apk   (최근 10개 유지)
          → MM 카드 "✅ [안드로이드 APK] DEV 빌드 성공" (APK 파일·최신 APK 링크)
```

## 구성

| 항목 | 값 |
| --- | --- |
| Jenkins 작업 | `android-apk`. 웹훅 주소가 되므로 이 이름 그대로 써요 |
| 빌드 | master `prodRelease` (`com.doljabi.app`), dev `devDebug` (`com.doljabi.app.dev`). 패키지가 달라 한 폰에 같이 깔려요. 빌드 변형은 `android/README.md` |
| 서명 | master: Credentials `android-keystore`(파일)·`android-keystore-password`·`android-key-alias`·`android-key-password` 를 `KEYSTORE_*` 환경변수로. dev: Credential `android-debug-keystore`(파일, 공용 debug 키)를 `DEBUG_KEYSTORE_PATH` 로 (`infra/SECRETS.md` §2·§3) |
| 버전 | versionCode = Jenkins 빌드 번호 (develop·master 가 같은 번호를 이어 써서 띄엄띄엄 커져요), versionName `1.0` |
| APK 폴더 | 서버 `/var/www/doljabi/apk` ↔ Jenkins `/srv/apk` (`infra/jenkins/.env` 의 `APK_DIR`). dev 앱은 그 안 `dev/` (없으면 Jenkins 가 만듦) |
| 내려받기 | master `https://<도메인>/apk/latest.apk`, dev `https://<도메인>/apk/dev/latest.apk` (Nginx `/apk/`, `infra/nginx/README.md`) |
| dev 앱 서버 주소 | `android/Jenkinsfile` 의 `DEV_API_BASE_URL` (`https://k15a203.p.ssafy.io/`) |
| MM 알림 링크 | `infra/jenkins/.env` 의 `APK_PUBLIC_URL` (예: `https://<도메인>/apk`). 비우면 파일 이름만 나와요 |
| JDK·SDK | Gradle 이 첫 빌드 때 JDK 25 와 SDK Platform 37·Build-Tools 36 을 받아요. `jenkins-home`·`android-sdk` 볼륨에 남아서 다음부터는 안 받아요 |

prod 빌드의 서버 주소(`BuildConfig.API_BASE_URL`)는 메인 서버 `https://k15a203.p.ssafy.io/` 예요 (`android/app/build.gradle.kts`, S15P31A203-202). 10/23 MR !70 으로 통신 코드가 `master` 에 먼저 들어가 그사이 배포 APK 는 닿지 않는 주소(`https://api.invalid/`)로 요청했고, 10/25 MR !74 부터 서버에 붙어요.
확인(10/25): `/apk/latest.apk`(`com.doljabi.app`, versionCode 17) 코드 안에 새 주소가 있음, 토큰 없이 `https://k15a203.p.ssafy.io/api/v1/users/me` → 401(BE 응답).

## 처음 한 번 설정 (서버를 받은 뒤, S15P31A203-195)

1. Jenkins 가 떠 있고 Credentials 가 등록돼 있어야 해요 (`infra/jenkins/README.md`, S15P31A203-66). release 키 4개와 `mm-webhook-url` 이에요.
   dev 앱용으로 **`android-debug-keystore`**(Kind: Secret file, 공용 debug keystore 파일)를 하나 더 등록해요. 키 파일은 유진 님이 직접 올려요.
2. APK 폴더를 Jenkins(uid 1000)가 쓸 수 있게 해요.
   ```bash
   sudo install -d -m 0755 /var/www/doljabi/apk   # Nginx 설정 때 만들었으면 생략
   sudo chown 1000:1000 /var/www/doljabi/apk
   ```
3. `infra/jenkins/.env` 에 `APK_DIR=/var/www/doljabi/apk`, `APK_PUBLIC_URL=https://<도메인>/apk` 를 넣고, `infra/jenkins` 에서 `docker compose up -d` 로 다시 띄워요.
4. Jenkins 에서 Pipeline 작업 `android-apk` 를 만들어요. 작업 하나가 develop·master 를 둘 다 받아요.
   - General: 매개변수를 **만들지 않아요.** `gitlabSourceBranch` 매개변수를 만들면 그 기본값이 웹훅이 넘긴 브랜치를 덮어써서 늘 기본값 브랜치만 빌드돼요 (10/23 겪음). 브랜치 이름은 GitLab 플러그인이 웹훅을 받을 때 넣어 줘요
   - Build Triggers: "Build when a change is pushed to GitLab" → Push Events 만 켜요(Approved Merge Requests·Comments 도 끔). 고급 → Allowed branches "Filter branches by name" Include 에 `develop, master` (입력할 때 HTTP 500 검사 오류가 뜨면 "Allow all branches" 로 둬도 돼요. GitLab 웹훅과 Jenkinsfile 이 이미 develop·master 만 걸러요). Secret token 을 Generate 하고 Save
   - Definition: Pipeline script from SCM → Git, 레포 `https://lab.ssafy.com/s15-final/S15P31A203.git`, Credentials `gitlab-token`
   - Branch Specifier: `origin/${gitlabSourceBranch}`, Script Path: `android/Jenkinsfile`, **Lightweight checkout 끔** (브랜치 이름에 변수를 쓰려면 꺼야 해요)
5. GitLab 레포 Settings → Webhooks (Maintainer 권한 필요)
   - URL: `https://<도메인>/project/android-apk`
   - Secret token: 4번에서 만든 값 (레포·문서·메신저에 적지 않음)
   - Trigger: Push events. 브랜치는 Regular expression `^(develop|master)$` (이 방식이 없으면 All branches, Jenkins 쪽 필터가 걸러요). SSL verification 켬
   - 저장 후 Test → Push events 로 Jenkins 빌드가 시작되는지 봐요.

## 실패했을 때

- 테스트·빌드·서명 확인에서 실패하면 APK 를 올리지 않아요. `latest.apk` 는 이전 성공본 그대로예요.
- release 키 Credential 이 없거나 틀리면 "Build APK (master)" 단계에서, 공용 debug 키 Credential(`android-debug-keystore`)이 없거나 다른 키면 "Build APK (dev)" 단계에서 멈춰요.
- APK 폴더가 없거나 쓸 수 없으면 맨 처음 "Check APK dir" 단계에서 멈춰요. 위 2번 권한을 확인해요.
- 실패하면 MM 에 빨간 카드 "❌ [안드로이드 APK] PROD 빌드 실패" / "❌ [안드로이드 APK] DEV 빌드 실패"가 와요. 마지막 로그 30줄과 Jenkins 콘솔 링크(SSH 터널 필요)가 붙어요. MM 알림이 실패해도 빌드 결과는 그대로예요.
- 코드를 받다가 실패해도 알림이 가요. 이때는 브랜치를 몰라서 제목이 "❌ [안드로이드 APK] 확인 전 빌드 실패"예요. Jenkins 기본 코드 받기를 끄고(`skipDefaultCheckout`) 첫 단계 Checkout 에서 받아요. 기본 코드 받기에서 실패하면 작업 폴더가 없어 알림을 못 보냈어요 (10/23 겪음).

## 노트북에서 확인한 것 (10/21)

MR !5 Jenkins 이미지에 로컬 git 저장소와 **검증 전용 가짜 release 키**를 넣고 `android-apk` 작업을 5번 돌렸어요. 확인 후 컨테이너·볼륨·이미지는 지웠어요.

- #1 실패: AGP 9 는 release 용 단위 테스트 태스크가 없어서, 테스트를 `testProdDebugUnitTest` 로 바꿈
- #2 성공 (4분 4초): SDK Platform 37·Build-Tools 36, JDK 25(Eclipse Adoptium 25.0.3) 자동 다운로드, 시험용 키 서명 확인, `doljabi-2.apk`·`latest.apk` 올림
- #3·#4 성공 (1분 30초대): versionCode 3·4, `latest.apk` 교체
- #5 일부러 실패: release 키 Credential 을 지우니 "Build APK" 에서 멈추고 `latest.apk` 는 #4 그대로
- MM Credential 이 없을 때 알림만 건너뜀
- 빌드별 APK 10개 유지 정리는 파일이 3개뿐이라 실제로 지워지는 것까지는 못 봄

## 서버 받은 뒤 확인할 것 (S15P31A203-195)

- APK 폴더 권한을 바꾼 뒤 첫 빌드 성공
- 서버 메모리로 release 빌드(R8 압축)가 되는지. 모자라면 `android/gradle.properties` 의 `org.gradle.jvmargs` 나 swap 을 조정
- GitLab 웹훅 Test 로 빌드 시작, `dev` 실제 머지 → dev 앱·MM 알림 → `https://<도메인>/apk/dev/latest.apk`, `master` 실제 머지 → MM 알림 → `https://<도메인>/apk/latest.apk` 내려받아 폰에 설치
- `android/` 가 안 바뀐 머지에서는 빌드를 건너뛰는지 (콘솔에 "빌드 안 함")
- 빌드 로그의 `certificate SHA-1 digest` 가 실제 release 키 `DC:C7:…:C7:E0` 인지 (인프라 세팅 가이드 0-4 표)
- 빌드별 APK 가 10개를 넘으면 오래된 것부터 지워지는지

## 서버에서 확인한 것 (10/23, S15P31A203-195)

| 확인 | 결과 |
|---|---|
| Jenkins 작업 `android-apk`, GitLab 웹훅 | 웹훅 Test → HTTP 200, Jenkins 빌드 생성 |
| 처음 겪은 문제 | 작업 매개변수 `gitlabSourceBranch`(기본값 `master`)를 만들었더니 dev 웹훅이 와도 master(그때는 옛 Jenkinsfile)를 빌드함 → 매개변수를 지우고 해결 |
| dev | 웹훅 Test → dev 앱 빌드(dev `91c14ac`), 공용 debug 키 확인 통과, `https://k15a203.p.ssafy.io/apk/dev/latest.apk` 약 30MB, MM 알림 |
| master | 실제 머지(MR !58) → 배포용 APK 빌드, release 키 서명 확인 통과, 서버 메모리로 release 빌드(R8) 됨, `/apk/latest.apk` 교체, MM 알림 |
| 건너뛰기 | `android/` 가 안 바뀐 머지(MR !60)에서 콘솔에 "안 함", 알림 없음 |
| 카드 형식 | MR !59(dev)·!61(master) 머지 → 팀 예시처럼 칸(환경·브랜치·빌드 번호·커밋·APK 파일) 카드. 실패 카드와 마지막 로그는 임시 작업 `alert-test`(같은 알림 코드로 일부러 실패)로 확인하고 작업은 지움 |
| 코드 받기 실패 | `backend-deploy` 다시 실행(Replay)이 "Couldn't find any revision to build" 로 실패했는데 post 도 작업 폴더가 없어 알림을 못 보냄 (BACKEND.md). 구조가 같아서 `android/Jenkinsfile` 도 `skipDefaultCheckout` + Checkout 단계로 같이 고침 (MR !69) |
| 파트 표시 | MR !69 dev 머지 → "✅ [안드로이드 APK] DEV 빌드 성공", MR !70 master 머지 → "✅ [안드로이드 APK] PROD 빌드 성공". !70 은 박지원 님 앱 작업(로그인·온보딩·네트워크 등)이 처음 들어간 배포 빌드였고 R8 통과, `/apk/latest.apk` 17:24 교체 |
| 첫 빌드 | JDK 25·SDK 37·Gradle 를 받느라 오래 걸림. 그다음부터는 볼륨에 남아서 빨라짐 |
