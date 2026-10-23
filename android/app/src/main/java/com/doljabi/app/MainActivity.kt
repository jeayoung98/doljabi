package com.doljabi.app

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import androidx.compose.runtime.getValue
import androidx.core.splashscreen.SplashScreen.Companion.installSplashScreen
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.doljabi.app.core.designsystem.theme.DoljabiTheme
import com.doljabi.app.navigation.AppStartState
import com.doljabi.app.navigation.AppStartViewModel
import com.doljabi.app.navigation.DoljabiApp
import dagger.hilt.android.AndroidEntryPoint

@AndroidEntryPoint
class MainActivity : ComponentActivity() {

    private val appStartViewModel: AppStartViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        // SPL-001 은 시스템 스플래시다 (테마 Theme.Doljabi.Splash)
        // 로그인 확인(AppStartViewModel)이 끝날 때까지 스플래시를 유지한다
        installSplashScreen().setKeepOnScreenCondition {
            appStartViewModel.state.value is AppStartState.Checking
        }
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            DoljabiTheme {
                val state by appStartViewModel.state.collectAsStateWithLifecycle()
                val ready = state as? AppStartState.Ready
                if (ready != null) {
                    DoljabiApp(
                        start = ready.start,
                        sessionExpired = appStartViewModel.sessionExpired,
                        onLogout = appStartViewModel::logout
                    )
                }
            }
        }
    }
}
