# 돌잡이 BE 이미지 (인프라 소유, CLAUDE.md §1)
# 빌드: backend 폴더에서 `docker build -t doljabi-backend .`
#       또는 infra/server compose 의 backend 서비스로 `docker compose ... build backend`
# 테스트는 Jenkins 파이프라인에서 따로 돌린다. 여기서는 jar 만 만든다.
# BuildKit 전용 문법(RUN --mount 등)은 쓰지 않는다. Jenkins 이미지에 buildx 가 없어도 빌드되게.

# 1단계: 빌드 (JDK 21)
FROM eclipse-temurin:21-jdk AS build
WORKDIR /workspace

# Gradle 배포판을 먼저 받아 레이어로 남긴다. wrapper 버전이 안 바뀌면 다음 빌드에서 다시 받지 않는다.
COPY gradlew ./
COPY gradle gradle
RUN chmod +x gradlew && ./gradlew --version --no-daemon

# 플러그인과 의존성 일부를 미리 받아 레이어로 남긴다. 빌드 설정이 안 바뀌면 다음 빌드에서 재사용한다.
# 전부는 아니다 (나머지 jar 는 bootJar 때 받는다). src 만 바뀐 빌드 기준 bootJar 38초 → 26초 (10/19 로컬 측정)
COPY settings.gradle build.gradle ./
RUN ./gradlew dependencies --no-daemon > /dev/null

COPY src src
RUN ./gradlew bootJar -x test --no-daemon \
 && find build/libs -name '*.jar' ! -name '*-plain.jar' -exec cp {} /workspace/app.jar \;

# 2단계: 실행 (JRE 21)
FROM eclipse-temurin:21-jre
WORKDIR /app

ENV TZ=Asia/Seoul

# root 로 돌리지 않는다
RUN groupadd --system spring && useradd --system --gid spring --no-create-home spring
COPY --from=build --chown=spring:spring /workspace/app.jar app.jar
USER spring

EXPOSE 8080

# compose 의 healthcheck 가 /api/actuator/health 를 curl 로 확인한다 (curl 은 베이스 이미지에 있음)
# JVM 옵션은 JAVA_TOOL_OPTIONS 환경변수로 넘긴다 (예: -XX:MaxRAMPercentage=75)
ENTRYPOINT ["java", "-jar", "/app/app.jar"]
