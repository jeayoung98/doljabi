package com.doljabi.app.feature.lgn

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.doljabi.app.core.data.repository.AuthRepository
import com.doljabi.app.core.network.ApiException
import dagger.hilt.android.lifecycle.HiltViewModel
import javax.inject.Inject
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

@HiltViewModel
class LoginViewModel @Inject constructor(private val authRepository: AuthRepository) : ViewModel() {

    private val _uiState = MutableStateFlow(LoginUiState())
    val uiState: StateFlow<LoginUiState> = _uiState.asStateFlow()

    fun onGoogleLoginClick() {
        if (_uiState.value.isLoading) return
        _uiState.update { it.copy(isLoading = true, hasError = false) }
        viewModelScope.launch {
            try {
                // Google ID 토큰은 Credential Manager 연동 뒤에 받는다
                // (dev 용 Android OAuth 클라이언트 등록 후)
                // 지금은 Fake 저장소만 쓰므로 자리 표시 값을 넘긴다
                val result = authRepository.loginWithGoogle(idToken = PENDING_GOOGLE_ID_TOKEN)
                val next =
                    if (result.onboarding.completed) AfterLogin.Home else AfterLogin.Onboarding
                _uiState.update { it.copy(isLoading = false, afterLogin = next) }
            } catch (e: ApiException) {
                _uiState.update { it.copy(isLoading = false, hasError = true) }
            }
        }
    }

    fun onNavigated() {
        _uiState.update { it.copy(afterLogin = null) }
    }

    private companion object {
        const val PENDING_GOOGLE_ID_TOKEN = "pending-google-id-token"
    }
}
