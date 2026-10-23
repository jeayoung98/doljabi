package com.doljabi.app.feature.lgn

import androidx.lifecycle.SavedStateHandle
import app.cash.turbine.test
import com.doljabi.app.core.data.local.InMemoryTokenStore
import com.doljabi.app.core.data.model.BasicBodyProfile
import com.doljabi.app.core.data.model.LoginResult
import com.doljabi.app.core.data.repository.AuthRepository
import com.doljabi.app.core.data.repository.FakeAccountState
import com.doljabi.app.core.data.repository.FakeAuthRepository
import com.doljabi.app.core.data.repository.FakeUserRepository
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
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class LoginViewModelTest {
    @get:Rule
    val mainDispatcherRule = MainDispatcherRule()

    private val tokenStore = InMemoryTokenStore()
    private val state = FakeAccountState()
    private val authRepository = FakeAuthRepository(tokenStore, state)
    private val userRepository = FakeUserRepository(tokenStore, state)

    private fun viewModel(auth: AuthRepository = authRepository, consentPending: Boolean = false) =
        LoginViewModel(
            auth,
            userRepository,
            SavedStateHandle(mapOf(LoginViewModel.CONSENT_PENDING_KEY to consentPending))
        )

    @Test
    fun `처음 가입한 회원은 로그인 뒤 동의 시트가 뜬다`() = runTest {
        val viewModel = viewModel()

        viewModel.onGoogleLoginClick()
        assertTrue(viewModel.uiState.value.isLoading)
        advanceUntilIdle()

        assertFalse(viewModel.uiState.value.isLoading)
        assertNotNull(viewModel.uiState.value.consentSheet)
        assertNull(viewModel.uiState.value.afterLogin)
    }

    @Test
    fun `필수 동의를 모두 하면 저장하고 온보딩으로 간다`() = runTest {
        val viewModel = viewModel()
        viewModel.onGoogleLoginClick()
        advanceUntilIdle()

        viewModel.onConsentAgreeClick()
        assertFalse("필수 동의 전에는 저장하지 않는다", state.consentDone)

        viewModel.onConsentToggle(TermsType.TermsOfService)
        viewModel.onConsentToggle(TermsType.Privacy)
        viewModel.onConsentToggle(TermsType.VideoStorage)
        viewModel.onConsentAgreeClick()
        advanceUntilIdle()

        assertTrue(state.consentDone)
        assertEquals(AfterLogin.Onboarding, viewModel.uiState.value.afterLogin)
        assertNotNull("시트는 로그인 화면과 함께 사라진다", viewModel.uiState.value.consentSheet)
    }

    @Test
    fun `전체 동의는 모두 켜고 다시 누르면 모두 끈다`() = runTest {
        val viewModel = viewModel(consentPending = true)

        viewModel.onConsentToggleAll()
        assertTrue(viewModel.uiState.value.consentSheet!!.allAgreed)

        viewModel.onConsentToggleAll()
        assertFalse(viewModel.uiState.value.consentSheet!!.agreement.termsOfService)
    }

    @Test
    fun `동의를 안 하고 앱을 켜면 동의 시트부터 뜬다`() {
        assertNotNull(viewModel(consentPending = true).uiState.value.consentSheet)
        assertNull(viewModel(consentPending = false).uiState.value.consentSheet)
    }

    @Test
    fun `동의 시트를 닫으면 로그아웃한다`() = runTest {
        val viewModel = viewModel()
        viewModel.onGoogleLoginClick()
        advanceUntilIdle()

        authRepository.isLoggedIn.test {
            assertTrue(awaitItem())
            viewModel.onConsentDismiss()
            advanceUntilIdle()
            assertFalse(awaitItem())
        }
        assertNull(viewModel.uiState.value.consentSheet)
    }

    @Test
    fun `가입을 마친 회원은 홈으로 가고 이동한 뒤에는 목적지를 지운다`() = runTest {
        state.nickname = "홀드왕"
        state.consentDone = true
        state.bodyProfile = BasicBodyProfile(heightCm = 172.0, weightKg = 65.0, armSpanCm = null)
        val viewModel = viewModel()

        viewModel.onGoogleLoginClick()
        advanceUntilIdle()
        assertEquals(AfterLogin.Home, viewModel.uiState.value.afterLogin)

        viewModel.onNavigated()
        assertNull(viewModel.uiState.value.afterLogin)
    }

    @Test
    fun `로그인에 실패하면 오류를 보여준다`() = runTest {
        val viewModel = viewModel(auth = FailingAuthRepository())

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
