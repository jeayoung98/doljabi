import java.util.Properties

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.compose)
    alias(libs.plugins.kotlin.serialization)
    alias(libs.plugins.ksp)
    alias(libs.plugins.hilt)
}

// 서명·서버 주소 값은 로컬에서는 local.properties, Jenkins 에서는 환경변수에서 같은 이름으로 읽는다 (infra/SECRETS.md §3)
val localProperties =
    Properties().apply {
        val file = rootProject.file("local.properties")
        if (file.exists()) file.inputStream().use { load(it) }
    }

fun localValue(name: String): String? =
    localProperties.getProperty(name) ?: providers.environmentVariable(name).orNull

val debugKeystorePath = localValue("DEBUG_KEYSTORE_PATH")
val releaseKeystorePath = localValue("KEYSTORE_PATH")

// dev 서버 주소. 없으면 에뮬레이터에서 이 PC 의 BE(8080)로 가는 주소. BE 경로는 /api/v1/... 이라 주소는 서버 루트까지만 쓴다
val devApiBaseUrl = localValue("DEV_API_BASE_URL") ?: "http://10.0.2.2:8080/"

// dev 빌드에서 서버 대신 가짜 데이터(Fake Repository)를 쓸지 (S15P31A203-200)
// BE API 가 준비되면 local.properties 에 USE_FAKE_API=false
val devUseFakeApi = localValue("USE_FAKE_API") ?: "true"

// Jenkins 는 빌드 번호를 VERSION_CODE 로 넘긴다 (android/Jenkinsfile). 폰·Play 는 이전보다 큰 값이어야 업데이트로 받아들인다
val appVersionCode = localValue("VERSION_CODE")?.toInt() ?: 1

// Jenkins(JENKINS_HOME 이 있음)는 release 만 만들어서 경고하지 않는다
if (debugKeystorePath == null && providers.environmentVariable("JENKINS_HOME").orNull == null) {
    logger.warn(
        "DEBUG_KEYSTORE_PATH 가 없어 이 PC 의 기본 debug 키로 서명해요. Google 로그인이 안 되니 android/README.md 의 서명 절을 보세요"
    )
}

android {
    namespace = "com.doljabi.app"
    compileSdk {
        version = release(37)
    }

    defaultConfig {
        applicationId = "com.doljabi.app"
        // 요구사항 NFR-07: Android 15(API 35) 이상
        minSdk = 35
        targetSdk = 37
        versionCode = appVersionCode
        versionName = "1.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    signingConfigs {
        // 팀 공용 debug 키 (S15P31A203-83). 별칭·비밀번호는 안드로이드 기본 debug 값이라 경로만 받는다
        getByName("debug") {
            if (debugKeystorePath != null) {
                storeFile = file(debugKeystorePath)
                storePassword = "android"
                keyAlias = "androiddebugkey"
                keyPassword = "android"
            }
        }
        create("release") {
            if (releaseKeystorePath != null) {
                storeFile = file(releaseKeystorePath)
                storePassword = localValue("KEYSTORE_PASSWORD")
                keyAlias = localValue("KEY_ALIAS")
                keyPassword = localValue("KEY_PASSWORD")
            }
        }
    }

    // 접속할 서버별 빌드 (S15P31A203-110). dev 는 패키지가 달라서 prod 앱과 한 폰에 같이 깔린다
    flavorDimensions += "server"
    productFlavors {
        create("dev") {
            dimension = "server"
            isDefault = true
            applicationIdSuffix = ".dev"
            versionNameSuffix = "-dev"
            buildConfigField("String", "API_BASE_URL", "\"$devApiBaseUrl\"")
            buildConfigField("boolean", "USE_FAKE_API", devUseFakeApi)
        }
        create("prod") {
            dimension = "server"
            // 메인 서버 (S15P31A203-202). release 는 https 만 되니 https 로 쓴다
            buildConfigField("String", "API_BASE_URL", "\"https://k15a203.p.ssafy.io/\"")
            // 배포 빌드는 항상 실제 서버를 쓴다
            buildConfigField("boolean", "USE_FAKE_API", "false")
        }
    }

    buildTypes {
        release {
            // release 키 값이 없으면 서명 안 된 APK·AAB 가 나온다
            if (releaseKeystorePath != null) {
                signingConfig = signingConfigs.getByName("release")
            }
            optimization {
                enable = true
                packageScope = setOf("androidx.**", "kotlin.**", "kotlinx.**")
            }
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
    buildFeatures {
        compose = true
        buildConfig = true
    }
}

// dev 는 로컬 BE 에 붙는 개발용이라 debug 로만 빌드한다. 배포(Jenkins APK·Play)는 prod release (S15P31A203-110)
androidComponents {
    beforeVariants(selector().withFlavor("server" to "dev").withBuildType("release")) { variant ->
        variant.enable = false
    }
}

dependencies {
    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.compose.material3)
    implementation(libs.androidx.compose.ui)
    implementation(libs.androidx.compose.ui.graphics)
    implementation(libs.androidx.compose.ui.tooling.preview)
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.core.splashscreen)
    implementation(libs.androidx.navigation.compose)
    implementation(libs.androidx.datastore.preferences)
    implementation(libs.retrofit)
    implementation(libs.retrofit.converter.kotlinx.serialization)
    implementation(libs.okhttp)
    implementation(libs.okhttp.logging.interceptor)
    implementation(libs.kotlinx.serialization.json)
    implementation(libs.androidx.lifecycle.runtime.ktx)
    implementation(libs.androidx.lifecycle.runtime.compose)
    implementation(libs.androidx.lifecycle.viewmodel.compose)
    implementation(libs.androidx.hilt.navigation.compose)
    implementation(libs.hilt.android)
    ksp(libs.hilt.compiler)
    testImplementation(libs.junit)
    testImplementation(libs.kotlinx.coroutines.test)
    testImplementation(libs.turbine)
    androidTestImplementation(platform(libs.androidx.compose.bom))
    androidTestImplementation(libs.androidx.compose.ui.test.junit4)
    androidTestImplementation(libs.androidx.espresso.core)
    androidTestImplementation(libs.androidx.junit)
    debugImplementation(libs.androidx.compose.ui.test.manifest)
    debugImplementation(libs.androidx.compose.ui.tooling)
}
