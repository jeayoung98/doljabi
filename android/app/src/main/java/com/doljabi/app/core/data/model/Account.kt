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

data class WithdrawResult(val requestedAt: OffsetDateTime, val scheduledDeleteAt: OffsetDateTime)
