#!/usr/bin/env bash
# android 커밋 전 검사 (루트 CLAUDE.md §5). exit 0 = 통과, 그 밖 = 실패.
# Jira 키트의 .claude/hooks/commit-gate.sh 가 android/ 에 바뀐 파일이 있으면 git commit 전에 자동으로 돌린다.
# 손으로 돌릴 때: bash android/scripts/commit-gate.sh (어느 폴더에서 실행해도 된다)
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1   # android/

# Android SDK 위치는 local.properties 의 sdk.dir 또는 ANDROID_HOME. android/ 를 Android Studio 로 한 번 열면 local.properties 가 생긴다
if [ ! -f local.properties ] && [ -z "${ANDROID_HOME:-}" ]; then
  echo "Android SDK 를 못 찾음: android/ 를 Android Studio 로 한 번 열거나 ANDROID_HOME 을 지정하세요" >&2
  exit 1
fi

# JAVA_HOME 이 없으면 Android Studio 에 들어 있는 JDK 를 쓴다 (기본 설치 경로)
if [ -z "${JAVA_HOME:-}" ]; then
  for jbr in "/c/Program Files/Android/Android Studio/jbr" "/Applications/Android Studio.app/Contents/jbr/Contents/Home"; do
    if [ -d "$jbr" ]; then
      export JAVA_HOME="$jbr"
      break
    fi
  done
fi

./gradlew spotlessCheck lint test assembleDebug --console=plain
