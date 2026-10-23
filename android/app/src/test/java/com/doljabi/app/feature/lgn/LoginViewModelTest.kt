package com.doljabi.app.feature.lgn

import com.doljabi.app.core.data.local.InMemoryTokenStore
import com.doljabi.app.core.data.model.LoginResult
import com.doljabi.app.core.data.repository.AuthRepository
import com.doljabi.app.core.data.repository.FakeAccountState
import com.doljabi.app.core.data.repository.FakeAuthRepository
import com.doljabi.app.core.network.ApiException
import com.doljabi.app.core.network.ErrorCode
import com.doljabi.app.testing.MainDispatcherRule
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class LoginViewModelTest {
    @get:Rule
    val mainDispatcherRule = MainDispatcherRule()

    private val state = FakeAccountState()
    private val authRepository = FakeAuthRepository(InMemoryTokenStore(), state)

    @Test
    fun `처음 가입한 회원은 온보딩으로 간다`() = runTest {
        val viewModel = LoginViewModel(authRepository)

        viewModel.onGoogleLoginClick()
        assertTrue(viewModel.uiState.value.isLoading)
        advanceUntilIdle()

        assertFalse(viewModel.uiState.value.isLoading)
        assertEquals(AfterLogin.Onboarding, viewModel.uiState.value.afterLogin)
    }

    @Test
    fun `가입을 마친 회원은 홈으로 가고 이동한 뒤에는 목적지를 지운다`() = runTest {
        state.nickname = "홀드왕"
        state.consentDone = true
        val viewModel = LoginViewModel(authRepository)

        viewModel.onGoogleLoginClick()
        advanceUntilIdle()
        assertEquals(AfterLogin.Home, viewModel.uiState.value.afterLogin)

        viewModel.onNavigated()
        assertNull(viewModel.uiState.value.afterLogin)
    }

    @Test
    fun `로그인에 실패하면 오류를 보여준다`() = runTest {
        val viewModel = LoginViewModel(FailingAuthRepository())

        viewModel.onGoogleLoginClick()
        advanceUntilIdle()

        assertTrue(viewModel.uiState.value.hasError)
        assertFalse(viewModel.uiState.value.isLoading)
        assertNull(viewModel.uiState.value.afterLogin)
    }

    private class FailingAuthRepository : AuthRepository {
        override val isLoggedIn: Flow<Boolean> = flowOf(false)

        override suspend fun loginWithGoogle(idToken: String): LoginResult =
            throw ApiException.Server(
                status = 401,
                code = ErrorCode.INVALID_GOOGLE_TOKEN,
                message = "Google 인증에 실패했습니다."
            )

        override suspend fun logout() = Unit
    }
}
