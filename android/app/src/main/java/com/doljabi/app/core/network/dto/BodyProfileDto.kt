package com.doljabi.app.core.network.dto

import kotlinx.serialization.Serializable

// PUT /api/v1/users/me/body-profile (302). 요청 본문이 프로필 전체를 바꾼다
// 선택 필드를 비워 보내면 서버 값도 지워지므로, 수정 화면은 기존 값을 채워서 보낸다
@Serializable
data class BodyProfileRequest(
    val heightCm: Double,
    val weightKg: Double,
    // null 이면 서버가 키 x 1.0 으로 저장한다 (armSpanEstimated = true)
    val armSpanCm: Double? = null,
    val gripStrengthKg: Double? = null,
    val age: Int? = null,
    val gender: String? = null
)

@Serializable
data class BodyProfileResponse(
    val heightCm: Double,
    val weightKg: Double,
    val armSpanCm: Double,
    val armSpanEstimated: Boolean,
    val gripStrengthKg: Double? = null,
    val age: Int? = null,
    val gender: String? = null,
    val onboardingCompleted: Boolean,
    val updatedAt: String
)
