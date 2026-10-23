package com.doljabi.app.core.network.dto

import kotlinx.serialization.Serializable

// POST /api/v1/auth/google
@Serializable
data class GoogleLoginRequest(val idToken: String)

@Serializable
data class GoogleLoginResponse(
    val accessToken: String,
    val refreshToken: String,
    val isNewUser: Boolean,
    val restored: Boolean,
    val onboarding: OnboardingDto
)

// POST /api/v1/auth/refresh
@Serializable
data class TokenRefreshRequest(val refreshToken: String)

@Serializable
data class TokenRefreshResponse(val accessToken: String, val refreshToken: String)

@Serializable
data class OnboardingDto(
    val nicknameSet: Boolean,
    val consentDone: Boolean,
    val bodyProfileDone: Boolean,
    val completed: Boolean
)
