package com.doljabi.app

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.core.splashscreen.SplashScreen.Companion.installSplashScreen
import com.doljabi.app.core.designsystem.theme.DoljabiTheme
import com.doljabi.app.navigation.DoljabiApp
import dagger.hilt.android.AndroidEntryPoint

@AndroidEntryPoint
class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        // SPL-001 은 시스템 스플래시로 띄운다 (테마 Theme.Doljabi.Splash)
        // 로그인 확인이 생기면(S15P31A203-116) setKeepOnScreenCondition 으로 확인이 끝날 때까지 유지하고
        // 결과에 따라 로그인 · 홈으로 보낸다. 지금은 항상 로그인부터 시작한다
        installSplashScreen()
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            DoljabiTheme {
                DoljabiApp()
            }
        }
    }
}
