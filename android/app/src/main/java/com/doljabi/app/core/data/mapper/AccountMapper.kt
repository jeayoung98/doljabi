package com.doljabi.app.core.data.mapper

import com.doljabi.app.core.data.model.LoginResult
import com.doljabi.app.core.data.model.NicknameCheck
import com.doljabi.app.core.data.model.NicknameUnavailableReason
import com.doljabi.app.core.data.model.OnboardingStatus
import com.doljabi.app.core.data.model.User
import com.doljabi.app.core.data.model.WithdrawResult
import com.doljabi.app.core.network.dto.GoogleLoginResponse
import com.doljabi.app.core.network.dto.NicknameCheckResponse
import com.doljabi.app.core.network.dto.OnboardingDto
import com.doljabi.app.core.network.dto.UserMeResponse
import com.doljabi.app.core.network.dto.WithdrawResponse
import java.time.OffsetDateTime

// 서버 응답(dto) → 화면 모델(model). 서버 필드 이름이 바뀌면 여기만 고친다

fun OnboardingDto.toModel() = OnboardingStatus(
    nicknameSet = nicknameSet,
    consentDone = consentDone,
    bodyProfileDone = bodyProfileDone,
    completed = completed
)

fun GoogleLoginResponse.toModel() = LoginResult(
    isNewUser = isNewUser,
    restored = restored,
    onboarding = onboarding.toModel()
)

fun UserMeResponse.toModel() = User(
    id = userId,
    nickname = nickname,
    email = email,
    onboarding = onboarding.toModel(),
    createdAt = OffsetDateTime.parse(createdAt)
)

fun NicknameCheckResponse.toModel() = NicknameCheck(
    nickname = nickname,
    available = available,
    reason = when (reason) {
        "DUPLICATED" -> NicknameUnavailableReason.Duplicated
        "INVALID_FORMAT" -> NicknameUnavailableReason.InvalidFormat
        else -> null
    }
)

fun WithdrawResponse.toModel() = WithdrawResult(
    requestedAt = OffsetDateTime.parse(withdrawRequestedAt),
    scheduledDeleteAt = OffsetDateTime.parse(scheduledDeleteAt)
)
