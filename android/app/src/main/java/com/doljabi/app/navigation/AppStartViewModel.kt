package com.doljabi.app.navigation

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.doljabi.app.core.data.repository.AuthRepository
import com.doljabi.app.core.data.repository.UserRepository
import com.doljabi.app.core.network.ApiException
import com.doljabi.app.core.network.AuthSessionEvents
import dagger.hilt.android.lifecycle.HiltViewModel
import javax.inject.Inject
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch

// 앱을 켰을 때 첫 화면 (SPL-001 스플래시가 떠 있는 동안 정한다)
enum class AppStart {
    Login,

    // 로그인했지만 약관 동의를 안 함 → 로그인 화면에서 동의 시트부터
    Consent,
    Onboarding,
    Home
}

sealed interface AppStartState {
    data object Checking : AppStartState

    data class Ready(val start: AppStart) : AppStartState
}

// SPL-001 분기 (스크린 패스 v0.6 규칙)
// - 로그인 안 됨 → LGN-001
// - 동의 안 함 → LGN-001-(002) 동의 시트
// - 동의는 했지만 기본 정보 미완료 → ONB-001
// - 정상 → HOM-001
@HiltViewModel
class AppStartViewModel @Inject constructor(
    private val authRepository: AuthRepository,
    private val userRepository: UserRepository,
    sessionEvents: AuthSessionEvents
) : ViewModel() {

    private val _state = MutableStateFlow<AppStartState>(AppStartState.Checking)
    val state: StateFlow<AppStartState> = _state.asStateFlow()

    // 로그인이 풀리면(재발급 실패 등) 로그인 화면으로 보낸다
    val sessionExpired: Flow<Unit> = sessionEvents.sessionExpired

    init {
        viewModelScope.launch {
            _state.value = AppStartState.Ready(decideStart())
        }
    }

    // 로그아웃: 서버 · 기기의 토큰을 지운다. 마이페이지 작업(S15P31A203-117)에서 MY 화면 ViewModel 로 옮긴다
    fun logout() {
        viewModelScope.launch { authRepository.logout() }
    }

    private suspend fun decideStart(): AppStart {
        if (!authRepository.isLoggedIn.first()) return AppStart.Login
        return try {
            val onboarding = userRepository.getMe().onboarding
            when {
                onboarding.completed -> AppStart.Home
                !onboarding.consentDone -> AppStart.Consent
                else -> AppStart.Onboarding
            }
        } catch (e: ApiException.Network) {
            // 인터넷이 없어도 로그인한 사람은 홈으로 보낸다. 각 화면이 연결 오류를 보여준다
            AppStart.Home
        } catch (e: ApiException) {
            AppStart.Login
        }
    }
}
