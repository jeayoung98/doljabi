package com.doljabi.app.core.data.repository

import app.cash.turbine.test
import com.doljabi.app.core.data.local.InMemoryTokenStore
import com.doljabi.app.core.data.model.BasicBodyProfile
import com.doljabi.app.core.data.model.ConsentAgreement
import com.doljabi.app.core.data.model.NicknameUnavailableReason
import com.doljabi.app.core.network.ApiException
import com.doljabi.app.core.network.ErrorCode
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class FakeAccountRepositoryTest {
    private val tokenStore = InMemoryTokenStore()
    private val state = FakeAccountState()
    private val authRepository = FakeAuthRepository(tokenStore, state)
    private val userRepository = FakeUserRepository(tokenStore, state)
    private val bodyProfileRepository = FakeBodyProfileRepository(state)

    @Test
    fun `로그인하면 토큰이 저장되고 로그아웃하면 지워진다`() = runTest {
        authRepository.isLoggedIn.test {
            assertFalse(awaitItem())

            val result = authRepository.loginWithGoogle("google-id-token")
            assertTrue(result.isNewUser)
            assertTrue(awaitItem())

            authRepository.logout()
            assertFalse(awaitItem())
        }
    }

    @Test
    fun `닉네임 확인은 API 규칙(2~12자, 한글 영문 숫자 밑줄)과 중복을 구분한다`() = runTest {
        assertEquals(
            NicknameUnavailableReason.Duplicated,
            userRepository.checkNickname("돌잡이").reason
        )
        assertEquals(
            NicknameUnavailableReason.InvalidFormat,
            userRepository.checkNickname("a").reason
        )
        assertEquals(
            NicknameUnavailableReason.InvalidFormat,
            userRepository.checkNickname("홀드-왕").reason
        )
        assertTrue(userRepository.checkNickname(" 홀드_왕12 ").available)
    }

    @Test
    fun `이미 쓰는 닉네임을 저장하면 NICKNAME_DUPLICATED 오류가 난다`() = runTest {
        try {
            userRepository.setNickname("돌잡이")
            fail("예외가 나야 한다")
        } catch (e: ApiException.Server) {
            assertEquals(ErrorCode.NICKNAME_DUPLICATED, e.code)
        }
    }

    @Test
    fun `동의 닉네임 신체 정보를 모두 저장하면 온보딩이 끝난다`() = runTest {
        assertFalse(userRepository.saveConsents(allAgreed()))
        assertFalse(userRepository.setNickname("홀드왕"))
        assertTrue(
            bodyProfileRepository.saveBasic(
                BasicBodyProfile(heightCm = 172.0, weightKg = 65.0, armSpanCm = null)
            )
        )
        assertTrue(userRepository.getMe().onboarding.completed)
    }

    @Test
    fun `필수 동의가 하나라도 빠지면 동의를 마친 것으로 보지 않는다`() = runTest {
        userRepository.saveConsents(allAgreed().copy(videoStorage = false))

        assertFalse(userRepository.getMe().onboarding.consentDone)
    }

    private fun allAgreed() = ConsentAgreement(
        termsOfService = true,
        privacy = true,
        videoStorage = true,
        location = false
    )
}
