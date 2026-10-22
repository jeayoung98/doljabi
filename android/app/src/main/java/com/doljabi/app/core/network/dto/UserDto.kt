package com.doljabi.app.core.network.dto

import kotlinx.serialization.Serializable

// GET /api/v1/users/me
@Serializable
data class UserMeResponse(
    val userId: Long,
    val nickname: String? = null,
    val email: String,
    val status: String,
    val onboarding: OnboardingDto,
    val createdAt: String
)

// GET /api/v1/users/nickname/check
@Serializable
data class NicknameCheckResponse(
    val nickname: String,
    val available: Boolean,
    val reason: String? = null
)

// PUT /api/v1/users/me/nickname
@Serializable
data class NicknameRequest(val nickname: String)

@Serializable
data class NicknameResponse(val nickname: String, val onboardingCompleted: Boolean)

// POST /api/v1/users/me/consents
// v7 동의 시트는 이용약관 · 개인정보 · 영상 보관(필수) + 위치(선택)인데 명세는 두 항목이라 BE 와 맞춰야 한다
@Serializable
data class ConsentRequest(val version: String, val bodyInfo: Boolean, val videoStorage: Boolean)

@Serializable
data class ConsentResponse(val agreedAt: String, val onboardingCompleted: Boolean)

// DELETE /api/v1/users/me
@Serializable
data class WithdrawResponse(val withdrawRequestedAt: String, val scheduledDeleteAt: String)
