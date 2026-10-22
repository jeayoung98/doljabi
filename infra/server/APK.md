# 앱 APK 자동 빌드

`master`에 머지되면 Jenkins 작업 `android-apk`가 배포용 APK를 만들어 서버 `/apk/` 폴더에 올리고 MM에 알려요 (S15P31A203-194). 파이프라인은 `android/Jenkinsfile`이에요.
서버를 받기 전에 노트북 Jenkins로 확인했고, 서버 적용은 S15P31A203-195예요.

10/22 브랜치 구조가 공용 `dev` → `master` 로 바뀌었어요 (S15P31A203-198). 그래서 S15P31A203-195 에서 아래를 같이 해요.
- Jenkins 작업이 빌드할 브랜치를 `android/jenkins` 대신 `master` 로 잡아요.
- `android/` 가 안 바뀐 머지에서는 APK 를 만들지 않게 Jenkinsfile 을 고쳐요. 이 수정은 파트 폴더 안 파일이라 `dev` 로 MR 해요.
- `dev` 머지 때 dev 앱(`devDebug`, `com.doljabi.app.dev`)을 만들어 `/apk/dev/latest.apk` 에 올리는 작업을 따로 만들어요. 공용 debug 키 Credential 과 `DEV_API_BASE_URL`(메인 서버 주소)이 필요해요.

## 흐름

```text
master 머지 → GitLab 웹훅 → https://<도메인>/project/android-apk (Nginx, POST만) → Jenkins android-apk
→ ./gradlew testProdDebugUnitTest
→ ./gradlew assembleProdRelease   (release 키는 Jenkins Credentials, versionCode = Jenkins 빌드 번호)
→ apksigner 로 서명 확인          (서명이 없거나 debug 키면 실패)
→ /srv/apk (= 서버 /var/www/doljabi/apk) 에 doljabi-<빌드 번호>.apk 와 latest.apk   (최근 10개 유지)
→ MM 알림 "새 APK #번호 (커밋) https://<도메인>/apk/latest.apk"
```

## 구성

| 항목 | 값 |
| --- | --- |
| Jenkins 작업 | `android-apk`. 웹훅 주소가 되므로 이 이름 그대로 써요 |
| 빌드 | `prodRelease` (`com.doljabi.app`, 메인 서버용). 빌드 변형은 `android/README.md` |
| 서명 | Credentials `android-keystore`(파일)·`android-keystore-password`·`android-key-alias`·`android-key-password` 를 Jenkinsfile 이 `KEYSTORE_*` 환경변수로 넘겨요 (`infra/SECRETS.md` §2·§3) |
| 버전 | versionCode = Jenkins 빌드 번호, versionName `1.0` |
| APK 폴더 | 서버 `/var/www/doljabi/apk` ↔ Jenkins `/srv/apk` (`infra/jenkins/.env` 의 `APK_DIR`) |
| 내려받기 | `https://<도메인>/apk/latest.apk` (Nginx `/apk/`, `infra/nginx/README.md`) |
| MM 알림 링크 | `infra/jenkins/.env` 의 `APK_PUBLIC_URL` (예: `https://<도메인>/apk`). 비우면 파일 이름만 나와요 |
| JDK·SDK | Gradle 이 첫 빌드 때 JDK 25 와 SDK Platform 37·Build-Tools 36 을 받아요. `jenkins-home`·`android-sdk` 볼륨에 남아서 다음부터는 안 받아요 |

prod 빌드의 서버 주소(`BuildConfig.API_BASE_URL`)는 메인 서버 도메인을 받은 뒤 `android/app/build.gradle.kts` 에 채워요. 지금(10/21)은 앱에 통신 코드가 없어서 그 전 APK 도 설치·실행은 되지만 서버에 못 붙어요.
통신 코드(Retrofit)가 들어간 뒤에도 비어 있으면 Retrofit 이 빈 주소에서 오류를 내서 그 코드가 도는 순간 앱이 꺼질 수 있어요. 통신 코드가 `master` 에 들어가기 전에 채워요.

## 처음 한 번 설정 (서버를 받은 뒤, S15P31A203-195)

1. Jenkins 가 떠 있고 Credentials 가 등록돼 있어야 해요 (`infra/jenkins/README.md`, S15P31A203-66). release 키 4개와 `mm-webhook-url` 이에요.
2. APK 폴더를 Jenkins(uid 1000)가 쓸 수 있게 해요.
   ```bash
   sudo install -d -m 0755 /var/www/doljabi/apk   # Nginx 설정 때 만들었으면 생략
   sudo chown 1000:1000 /var/www/doljabi/apk
   ```
3. `infra/jenkins/.env` 에 `APK_DIR=/var/www/doljabi/apk`, `APK_PUBLIC_URL=https://<도메인>/apk` 를 넣고, `infra/jenkins` 에서 `docker compose up -d` 로 다시 띄워요.
4. Jenkins 에서 Pipeline 작업 `android-apk` 를 만들어요.
   - Definition: Pipeline script from SCM → Git, 레포 `https://lab.ssafy.com/s15-final/S15P31A203.git`, Credentials `gitlab-token`
   - Branch: `*/master`, Script Path: `android/Jenkinsfile`
   - Build Triggers: "Build when a change is pushed to GitLab" → Push Events 만 켜고, 브랜치 필터에 `master`, 고급에서 Secret token 을 Generate
5. GitLab 레포 Settings → Webhooks (Maintainer 권한 필요)
   - URL: `https://<도메인>/project/android-apk`
   - Secret token: 4번에서 만든 값 (레포·문서·메신저에 적지 않음)
   - Trigger: Push events, 브랜치 `master`. SSL verification 켬
   - 저장 후 Test → Push events 로 Jenkins 빌드가 시작되는지 봐요.

## 실패했을 때

- 테스트·빌드·서명 확인에서 실패하면 APK 를 올리지 않아요. `latest.apk` 는 이전 성공본 그대로예요.
- release 키 Credential 이 없거나 틀리면 "Build APK" 단계에서 멈춰요.
- APK 폴더가 없거나 쓸 수 없으면 맨 처음 "Check APK dir" 단계에서 멈춰요. 위 2번 권한을 확인해요.
- 실패하면 MM 에 콘솔 링크가 와요. Jenkins 화면이라 SSH 터널로 열어요. MM 알림이 실패해도 빌드 결과는 그대로예요.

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
- GitLab 웹훅 Test 로 빌드 시작, `master` 실제 머지 → MM 알림 → `https://<도메인>/apk/latest.apk` 내려받아 폰에 설치
- 빌드 로그의 `certificate SHA-1 digest` 가 실제 release 키 `DC:C7:…:C7:E0` 인지 (인프라 세팅 가이드 0-4 표)
- 빌드별 APK 가 10개를 넘으면 오래된 것부터 지워지는지
