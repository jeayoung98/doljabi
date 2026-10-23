package com.doljabi.app.core.data.mapper

import com.doljabi.app.core.data.model.NicknameUnavailableReason
import com.doljabi.app.core.network.dto.NicknameCheckResponse
import com.doljabi.app.core.network.dto.OnboardingDto
import com.doljabi.app.core.network.dto.UserMeResponse
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class AccountMapperTest {

    @Test
    fun `닉네임 불가 사유를 화면 모델로 바꾼다`() {
        assertEquals(
            NicknameUnavailableReason.Duplicated,
            NicknameCheckResponse("돌잡이", available = false, reason = "DUPLICATED")
                .toModel()
                .reason
        )
        assertEquals(
            NicknameUnavailableReason.InvalidFormat,
            NicknameCheckResponse("!", available = false, reason = "INVALID_FORMAT")
                .toModel()
                .reason
        )
        assertNull(NicknameCheckResponse("홀드왕", available = true).toModel().reason)
    }

    @Test
    fun `내 정보의 가입 시각을 오프셋 시각으로 읽는다`() {
        val user = UserMeResponse(
            userId = 12L,
            nickname = null,
            email = "user@gmail.com",
            status = "ACTIVE",
            onboarding = OnboardingDto(
                nicknameSet = false,
                consentDone = true,
                bodyProfileDone = false,
                completed = false
            ),
            createdAt = "2026-10-20T14:03:00+09:00"
        ).toModel()

        assertNull(user.nickname)
        assertEquals(9 * 60 * 60, user.createdAt.offset.totalSeconds)
        assertEquals(14, user.createdAt.hour)
    }
}
