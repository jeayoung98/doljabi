// Top-level build file where you can add configuration options common to all sub-projects/modules.
plugins {
    alias(libs.plugins.android.application) apply false
    alias(libs.plugins.kotlin.compose) apply false
    alias(libs.plugins.kotlin.serialization) apply false
    alias(libs.plugins.hilt) apply false
    alias(libs.plugins.ksp) apply false
    alias(libs.plugins.spotless)
}

// 코드 모양은 ktlint 로 맞춘다. 규칙은 .editorconfig. 검사 ./gradlew spotlessCheck, 자동 수정 ./gradlew spotlessApply
// 대상은 소스 폴더만. **/*.kt 로 잡으면 build/ 까지 훑다가 같은 빌드에서 KSP 가 고치는 폴더를 못 읽고 가끔 실패한다 (S15P31A203-194)
spotless {
    kotlin {
        target("app/src/**/*.kt")
        // Compose 규칙(S15P31A203-197): Modifier 파라미터, 상태 끌어올리기, remember 누락 같은 Compose 실수를 잡는다
        ktlint(libs.versions.ktlint.get())
            .customRuleSets(
                listOf("io.nlopez.compose.rules:ktlint:${libs.versions.composeRules.get()}")
            )
    }
    kotlinGradle {
        target("*.gradle.kts", "app/*.gradle.kts")
        ktlint(libs.versions.ktlint.get())
    }
}
