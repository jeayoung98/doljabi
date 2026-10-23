package com.doljabi.app.feature.lgn

// LGN-001 구글 로그인 화면 상태
data class LoginUiState(
    val isLoading: Boolean = false,
    val hasError: Boolean = false,
    // 로그인에 성공하면 갈 곳. 화면이 이동한 뒤 onNavigated 로 지운다
    val afterLogin: AfterLogin? = null
)

enum class AfterLogin {
    // 온보딩까지 끝난 회원
    Home,

    // 처음 가입했거나 가입을 마치지 않은 회원
    Onboarding
}
