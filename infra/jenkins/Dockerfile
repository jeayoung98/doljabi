# 돌잡이 Jenkins 이미지: Jenkins LTS(JDK 21) + docker CLI + Android SDK
# 빌드: infra/jenkins 폴더에서 `docker compose build`
# 메인 서버(x86_64)용. Android SDK 빌드 도구는 ARM 리눅스를 지원하지 않는다.
FROM jenkins/jenkins:lts-jdk21

USER root

# docker CLI + buildx + compose 플러그인 (Docker 공식 apt 저장소)
# Jenkins 가 서버의 Docker 로 BE 이미지를 빌드·실행할 때 쓴다. Docker 엔진은 서버 것을 docker.sock 으로 빌려 쓴다.
# buildx 가 없으면 docker build 가 deprecated 된 옛 빌더로 돈다 (10/19 노트북 Jenkins 에서 경고 확인)
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl unzip \
 && install -m 0755 -d /etc/apt/keyrings \
 && curl -fsSL https://download.docker.com/linux/debian/gpg -o /etc/apt/keyrings/docker.asc \
 && chmod a+r /etc/apt/keyrings/docker.asc \
 && echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/debian $(. /etc/os-release && echo "$VERSION_CODENAME") stable" \
    > /etc/apt/sources.list.d/docker.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends docker-ce-cli docker-buildx-plugin docker-compose-plugin \
 && rm -rf /var/lib/apt/lists/*

# Android SDK command-line tools (stable 23.0)
# 새 버전: https://dl.google.com/android/repository/repository2-3.xml 의 cmdline-tools;latest
ENV ANDROID_HOME=/opt/android-sdk
ARG CMDLINE_TOOLS_ZIP=commandlinetools-linux-16111833_latest.zip
ARG CMDLINE_TOOLS_SHA1=e025545c62a8e64c7559119566a569fb1dec5f60
RUN curl -fsSL "https://dl.google.com/android/repository/${CMDLINE_TOOLS_ZIP}" -o /tmp/cmdline-tools.zip \
 && echo "${CMDLINE_TOOLS_SHA1}  /tmp/cmdline-tools.zip" | sha1sum -c - \
 && mkdir -p "${ANDROID_HOME}/cmdline-tools" \
 && unzip -q /tmp/cmdline-tools.zip -d "${ANDROID_HOME}/cmdline-tools" \
 && mv "${ANDROID_HOME}/cmdline-tools/cmdline-tools" "${ANDROID_HOME}/cmdline-tools/latest" \
 && rm /tmp/cmdline-tools.zip
ENV PATH="${PATH}:${ANDROID_HOME}/cmdline-tools/latest/bin:${ANDROID_HOME}/platform-tools"

# SDK 라이선스 동의 + platform-tools
# platforms·build-tools 는 앱 compileSdk 가 정해지면 첫 빌드 때 Gradle 이 알아서 받는다 (라이선스 동의가 미리 돼 있어야 함)
# cmdline-tools 23 부터 sdkmanager 가 deprecated 경고를 내지만 설치·라이선스 동의는 그대로 된다 (2026-10 확인)
RUN yes | sdkmanager --licenses > /dev/null \
 && sdkmanager --install "platform-tools" > /dev/null \
 && chown -R jenkins:jenkins "${ANDROID_HOME}"

USER jenkins

# 플러그인 미리 설치 (목록: plugins.txt)
COPY --chown=jenkins:jenkins plugins.txt /usr/share/jenkins/ref/plugins.txt
RUN jenkins-plugin-cli --plugin-file /usr/share/jenkins/ref/plugins.txt
