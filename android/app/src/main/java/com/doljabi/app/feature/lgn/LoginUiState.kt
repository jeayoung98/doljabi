package com.doljabi.app.feature.lgn

import com.doljabi.app.core.data.model.ConsentAgreement

// LGN-001 구글 로그인 화면 상태
data class LoginUiState(
    val isLoading: Boolean = false,
    val hasError: Boolean = false,
    // 약관 · 동의 시트(LGN-001-(002)). null 이면 닫힘
    val consentSheet: ConsentSheetState? = null,
    // 로그인 · 동의를 마치면 갈 곳. 화면이 이동한 뒤 onNavigated 로 지운다
    val afterLogin: AfterLogin? = null
)

data class ConsentSheetState(
    val agreement: ConsentAgreement = ConsentAgreement(
        termsOfService = false,
        privacy = false,
        videoStorage = false,
        location = false
    ),
    val isSaving: Boolean = false,
    val hasError: Boolean = false
) {
    val allAgreed: Boolean get() = agreement.requiredAgreed && agreement.location

    fun isChecked(type: TermsType): Boolean = when (type) {
        TermsType.TermsOfService -> agreement.termsOfService
        TermsType.Privacy -> agreement.privacy
        TermsType.VideoStorage -> agreement.videoStorage
        TermsType.Location -> agreement.location
    }
}

enum class AfterLogin {
    // 온보딩까지 끝난 회원
    Home,

    // 처음 가입했거나 가입을 마치지 않은 회원
    Onboarding
}
