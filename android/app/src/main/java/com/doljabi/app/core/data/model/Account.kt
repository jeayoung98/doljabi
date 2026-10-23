package com.doljabi.app.core.data.model

import java.time.OffsetDateTime

// 화면에서 쓰는 계정 · 회원 모델. 서버 응답 모양(core/network/dto)과 나눠 둔다

data class OnboardingStatus(
    val nicknameSet: Boolean,
    val consentDone: Boolean,
    val bodyProfileDone: Boolean,
    val completed: Boolean
)

data class LoginResult(
    val isNewUser: Boolean,
    // 탈퇴 유예 중이던 계정을 복구했으면 true. 화면은 복구 안내를 띄운다 (LGN-001-(001))
    val restored: Boolean,
    val onboarding: OnboardingStatus
)

data class User(
    val id: Long,
    val nickname: String?,
    val email: String,
    val onboarding: OnboardingStatus,
    val createdAt: OffsetDateTime
)

enum class NicknameUnavailableReason {
    Duplicated,
    InvalidFormat
}

data class NicknameCheck(
    val nickname: String,
    val available: Boolean,
    val reason: NicknameUnavailableReason?
)

// 닉네임 규칙 (API 명세 203). 서버가 다시 검사하므로 화면 안내와 미리 막기에만 쓴다
object NicknameRule {
    const val MIN_LENGTH = 2
    const val MAX_LENGTH = 12
    val PATTERN = Regex("^[가-힣a-zA-Z0-9_]{$MIN_LENGTH,$MAX_LENGTH}$")
}

// 약관 · 동의 시트(LGN-001-(002)) 에서 고른 항목. v7 기준 4개
// API 명세(204)는 아직 bodyInfo · videoStorage 두 항목이라 BE 수정이 필요하다
data class ConsentAgreement(
    val termsOfService: Boolean,
    val privacy: Boolean,
    val videoStorage: Boolean,
    val location: Boolean
) {
    val requiredAgreed: Boolean get() = termsOfService && privacy && videoStorage
}

data class WithdrawResult(val requestedAt: OffsetDateTime, val scheduledDeleteAt: OffsetDateTime)
