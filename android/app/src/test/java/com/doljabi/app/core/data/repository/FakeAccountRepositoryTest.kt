package com.doljabi.app.core.data.repository

import app.cash.turbine.test
import com.doljabi.app.core.data.local.InMemoryTokenStore
import com.doljabi.app.core.data.model.NicknameUnavailableReason
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class FakeAccountRepositoryTest {
    private val tokenStore = InMemoryTokenStore()
    private val state = FakeAccountState()
    private val authRepository = FakeAuthRepository(tokenStore, state)
    private val userRepository = FakeUserRepository(tokenStore, state)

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
    fun `닉네임 확인은 형식과 중복을 구분한다`() = runTest {
        assertEquals(
            NicknameUnavailableReason.Duplicated,
            userRepository.checkNickname("돌잡이").reason
        )
        assertEquals(
            NicknameUnavailableReason.InvalidFormat,
            userRepository.checkNickname("a").reason
        )
        assertTrue(userRepository.checkNickname(" 홀드왕 ").available)
    }

    @Test
    fun `닉네임과 동의를 모두 저장하면 온보딩이 끝난다`() = runTest {
        assertFalse(userRepository.setNickname("홀드왕"))
        assertTrue(userRepository.saveConsents(version = "2026.10"))
        assertTrue(userRepository.getMe().onboarding.completed)
    }
}
