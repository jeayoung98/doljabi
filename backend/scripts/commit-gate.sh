#!/usr/bin/env bash
# backend 커밋 전 검사. 레포 루트에서 실행된다 (.claude/hooks/commit-gate.sh 가 호출). exit 0 = 통과.
set -e
cd "$(dirname "$0")/.."

# JDK 가 PATH 에 없으면 Android Studio 에 들어 있는 JDK 를 쓴다 (Gradle 실행용. 컴파일용 JDK 21 은 Gradle 이 받는다)
if [ -z "$JAVA_HOME" ] && ! command -v java >/dev/null 2>&1; then
  for jbr in "/c/Program Files/Android/Android Studio/jbr" "$LOCALAPPDATA/Programs/Android Studio/jbr"; do
    [ -x "$jbr/bin/java.exe" ] && { export JAVA_HOME="$jbr"; break; }
  done
fi

bash ./gradlew test -q
