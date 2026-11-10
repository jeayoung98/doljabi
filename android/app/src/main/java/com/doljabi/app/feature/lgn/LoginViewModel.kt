package com.doljabi.app.feature.lgn

import androidx.lifecycle.SavedStateHandle
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.doljabi.app.core.data.model.OnboardingStatus
import com.doljabi.app.core.data.repository.AuthRepository
import com.doljabi.app.core.data.repository.UserRepository
import com.doljabi.app.core.network.ApiException
import dagger.hilt.android.lifecycle.HiltViewModel
import javax.inject.Inject
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

@HiltViewModel
class LoginViewModel @Inject constructor(
    private val authRepository: AuthRepository,
    private val userRepository: UserRepository,
    savedStateHandle: SavedStateHandle
) : ViewModel() {

    // 로그인은 했지만 동의를 안 한 채로 앱을 켜면 동의 시트부터 띄운다 (LoginDestination.consentPending)
    private val _uiState = MutableStateFlow(
        LoginUiState(
            consentSheet = if (savedStateHandle.get<Boolean>(CONSENT_PENDING_KEY) == true) {
                ConsentSheetState()
            } else {
                null
            }
        )
    )
    val uiState: StateFlow<LoginUiState> = _uiState.asStateFlow()

    fun onGoogleLoginClick() {
        if (_uiState.value.isLoading) return
        _uiState.update { it.copy(isLoading = true, hasError = false) }
        viewModelScope.launch {
            try {
                // Google ID 토큰은 Credential Manager 연동 뒤에 받는다
                // (dev 용 Android OAuth 클라이언트 등록 후)
                val result = authRepository.loginWithGoogle(idToken = PENDING_GOOGLE_ID_TOKEN)
                _uiState.update {
                    if (result.onboarding.consentDone) {
                        it.copy(isLoading = false, afterLogin = nextAfter(result.onboarding))
                    } else {
                        it.copy(isLoading = false, consentSheet = ConsentSheetState())
                    }
                }
            } catch (e: ApiException) {
                _uiState.update { it.copy(isLoading = false, hasError = true) }
            }
        }
    }

    fun onConsentToggle(type: TermsType) {
        updateSheet { sheet ->
            val a = sheet.agreement
            val next = when (type) {
                TermsType.TermsOfService -> a.copy(termsOfService = !a.termsOfService)
                TermsType.Privacy -> a.copy(privacy = !a.privacy)
                TermsType.VideoStorage -> a.copy(videoStorage = !a.videoStorage)
                TermsType.Location -> a.copy(location = !a.location)
            }
            sheet.copy(agreement = next, hasError = false)
        }
    }

    // 전체 동의: 하나라도 빠져 있으면 모두 켜고, 모두 켜져 있으면 모두 끈다
    fun onConsentToggleAll() {
        updateSheet { sheet ->
            val on = !sheet.allAgreed
            sheet.copy(
                agreement = sheet.agreement.copy(
                    termsOfService = on,
                    privacy = on,
                    videoStorage = on,
                    location = on
                ),
                hasError = false
            )
        }
    }

    // 동의하고 계속. 카메라 권한 요청은 S15P31A203-121 에서 이 뒤에 붙인다
    fun onConsentAgreeClick() {
        val sheet = _uiState.value.consentSheet ?: return
        if (sheet.isSaving || !sheet.agreement.requiredAgreed) return
        updateSheet { it.copy(isSaving = true, hasError = false) }
        viewModelScope.launch {
            try {
                val completed = userRepository.saveConsents(sheet.agreement)
                // 시트는 그대로 둔다. 로그인 화면과 함께 사라진다 (중간에 지우면 시트만 먼저 깜빡 사라짐)
                _uiState.update {
                    it.copy(afterLogin = if (completed) AfterLogin.Home else AfterLogin.Onboarding)
                }
            } catch (e: ApiException) {
                updateSheet { it.copy(isSaving = false, hasError = true) }
            }
        }
    }

    // 동의 시트를 닫으면 가입을 멈춘 것으로 보고 로그아웃한다 (스크린 패스 LGN-001-(002) 뒤로 가기)
    fun onConsentDismiss() {
        // 동의를 마치고 화면을 넘기는 중이면 로그아웃하지 않는다
        if (_uiState.value.afterLogin != null) return
        _uiState.update { it.copy(consentSheet = null) }
        viewModelScope.launch { authRepository.logout() }
    }

    fun onNavigated() {
        _uiState.update { it.copy(afterLogin = null) }
    }

    private fun nextAfter(onboarding: OnboardingStatus): AfterLogin =
        if (onboarding.completed) AfterLogin.Home else AfterLogin.Onboarding

    private fun updateSheet(transform: (ConsentSheetState) -> ConsentSheetState) {
        _uiState.update { state ->
            state.consentSheet?.let { state.copy(consentSheet = transform(it)) } ?: state
        }
    }

    companion object {
        // LoginDestination 의 인자 이름. 내비게이션 패키지를 직접 참조하지 않으려고 이름으로 읽는다
        const val CONSENT_PENDING_KEY = "consentPending"
        private const val PENDING_GOOGLE_ID_TOKEN = "pending-google-id-token"
    }
}
