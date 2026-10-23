package com.doljabi.app.navigation

import com.doljabi.app.core.data.local.InMemoryTokenStore
import com.doljabi.app.core.data.model.BasicBodyProfile
import com.doljabi.app.core.data.model.ConsentAgreement
import com.doljabi.app.core.data.model.NicknameCheck
import com.doljabi.app.core.data.model.User
import com.doljabi.app.core.data.model.WithdrawResult
import com.doljabi.app.core.data.repository.FakeAccountState
import com.doljabi.app.core.data.repository.FakeAuthRepository
import com.doljabi.app.core.data.repository.FakeUserRepository
import com.doljabi.app.core.data.repository.UserRepository
import com.doljabi.app.core.network.ApiException
import com.doljabi.app.core.network.AuthSessionEvents
import com.doljabi.app.testing.MainDispatcherRule
import java.io.IOException
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Rule
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class AppStartViewModelTest {
    @get:Rule
    val mainDispatcherRule = MainDispatcherRule()

    private val tokenStore = InMemoryTokenStore()
    private val state = FakeAccountState()
    private val authRepository = FakeAuthRepository(tokenStore, state)
    private val userRepository = FakeUserRepository(tokenStore, state)

    @Test
    fun `로그인하지 않았으면 로그인 화면부터`() = runTest {
        assertEquals(AppStart.Login, startWith(userRepository))
    }

    @Test
    fun `로그인했지만 약관에 동의하지 않았으면 동의부터`() = runTest {
        tokenStore.save("access", "refresh")

        assertEquals(AppStart.Consent, startWith(userRepository))
    }

    @Test
    fun `동의는 했지만 가입을 마치지 않았으면 온보딩부터`() = runTest {
        tokenStore.save("access", "refresh")
        state.consentDone = true

        assertEquals(AppStart.Onboarding, startWith(userRepository))
    }

    @Test
    fun `가입을 마쳤으면 홈부터`() = runTest {
        tokenStore.save("access", "refresh")
        state.nickname = "홀드왕"
        state.consentDone = true
        state.bodyProfile = BasicBodyProfile(heightCm = 170.0, weightKg = 65.0, armSpanCm = null)

        assertEquals(AppStart.Home, startWith(userRepository))
    }

    @Test
    fun `로그인했는데 인터넷이 없으면 홈부터`() = runTest {
        tokenStore.save("access", "refresh")

        assertEquals(AppStart.Home, startWith(OfflineUserRepository()))
    }

    private fun TestScope.startWith(users: UserRepository): AppStart {
        val viewModel = AppStartViewModel(authRepository, users, AuthSessionEvents())
        advanceUntilIdle()
        return (viewModel.state.value as AppStartState.Ready).start
    }

    private class OfflineUserRepository : UserRepository {
        private fun offline(): Nothing = throw ApiException.Network(IOException("offline"))

        override suspend fun getMe(): User = offline()

        override suspend fun checkNickname(nickname: String): NicknameCheck = offline()

        override suspend fun setNickname(nickname: String): Boolean = offline()

        override suspend fun saveConsents(agreement: ConsentAgreement): Boolean = offline()

        override suspend fun withdraw(): WithdrawResult = offline()
    }
}
