package com.doljabi.app.feature.onb

// ONB-001 기본 정보 아코디언. 닉네임 → 키 → 몸무게 → 팔 길이 순서로 하나씩 펼친다
enum class OnboardingStep {
    Nickname,
    Height,
    Weight,
    ArmSpan
}

enum class NicknameCheckState {
    // 아직 확인 안 함 (입력을 바꾸면 여기로 돌아온다)
    Idle,
    Checking,
    Available,
    Duplicated,
    InvalidFormat,

    // 서버에 닿지 못함
    Failed
}

data class OnboardingUiState(
    val expanded: OnboardingStep = OnboardingStep.Nickname,
    // 확인을 눌러 접은 단계들. 팔 길이는 확인 없이 펼쳐지면 끝난 것으로 본다 (ONB-001D)
    val confirmed: Set<OnboardingStep> = emptySet(),
    val nickname: String = "",
    val nicknameCheck: NicknameCheckState = NicknameCheckState.Idle,
    val heightCm: Double = DEFAULT_HEIGHT_CM,
    val weightKg: Double = DEFAULT_WEIGHT_KG,
    val armSpanCm: Double = DEFAULT_HEIGHT_CM,
    // 잘 모르겠어요 (ONB-001E). 서버에는 null 로 보내고 키와 같은 값으로 저장된다
    val armSpanUnknown: Boolean = false,
    val isSaving: Boolean = false,
    val hasError: Boolean = false,
    // 저장을 마치면 추가 정보 권유 시트(ONB-001-(001))를 띄운다
    val showExtraInfoSheet: Boolean = false
) {
    val canSubmit: Boolean
        get() = confirmed.containsAll(
            listOf(OnboardingStep.Nickname, OnboardingStep.Height, OnboardingStep.Weight)
        ) &&
            (expanded == OnboardingStep.ArmSpan || OnboardingStep.ArmSpan in confirmed) &&
            !isSaving

    // 화면에 보이는 팔 길이. 모르면 키와 같다
    val displayedArmSpanCm: Double get() = if (armSpanUnknown) heightCm else armSpanCm

    companion object {
        const val DEFAULT_HEIGHT_CM = 170.0
        const val DEFAULT_WEIGHT_KG = 65.0
    }
}
