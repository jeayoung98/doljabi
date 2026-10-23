package com.doljabi.app.feature.onb

import com.doljabi.app.core.data.local.InMemoryTokenStore
import com.doljabi.app.core.data.repository.FakeAccountState
import com.doljabi.app.core.data.repository.FakeBodyProfileRepository
import com.doljabi.app.core.data.repository.FakeUserRepository
import com.doljabi.app.testing.MainDispatcherRule
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class OnboardingViewModelTest {
    @get:Rule
    val mainDispatcherRule = MainDispatcherRule()

    private val state = FakeAccountState().apply { consentDone = true }
    private val viewModel = OnboardingViewModel(
        FakeUserRepository(InMemoryTokenStore(), state),
        FakeBodyProfileRepository(state)
    )

    @Test
    fun `형식이 틀린 닉네임은 서버에 묻지 않고 바로 막는다`() {
        viewModel.onNicknameChange("a")
        viewModel.onNicknameCheckClick()

        assertEquals(NicknameCheckState.InvalidFormat, viewModel.uiState.value.nicknameCheck)
    }

    @Test
    fun `중복 확인을 통과해야 다음 단계로 넘어간다`() = runTest {
        viewModel.onNicknameChange("돌잡이")
        viewModel.onNicknameCheckClick()
        advanceUntilIdle()
        assertEquals(NicknameCheckState.Duplicated, viewModel.uiState.value.nicknameCheck)

        viewModel.onConfirmClick()
        assertEquals(OnboardingStep.Nickname, viewModel.uiState.value.expanded)

        viewModel.onNicknameChange("홀드왕")
        viewModel.onNicknameCheckClick()
        advanceUntilIdle()
        viewModel.onConfirmClick()
        assertEquals(OnboardingStep.Height, viewModel.uiState.value.expanded)
    }

    @Test
    fun `닉네임을 바꾸면 중복 확인을 다시 해야 한다`() = runTest {
        passNickname("홀드왕")

        viewModel.onNicknameChange("홀드왕2")

        assertEquals(NicknameCheckState.Idle, viewModel.uiState.value.nicknameCheck)
        assertFalse(OnboardingStep.Nickname in viewModel.uiState.value.confirmed)
    }

    @Test
    fun `팔 길이는 키에서 시작하고 모르면 키와 같은 값을 보여준다`() = runTest {
        passNickname("홀드왕")
        viewModel.onHeightChange(181.5)
        viewModel.onConfirmClick()
        viewModel.onConfirmClick()

        assertEquals(181.5, viewModel.uiState.value.armSpanCm, 0.0)

        viewModel.onArmSpanChange(190.0)
        viewModel.onArmSpanUnknownToggle()
        assertEquals(181.5, viewModel.uiState.value.displayedArmSpanCm, 0.0)
    }

    @Test
    fun `팔 길이 단계까지 오면 저장할 수 있고 저장하면 추가 정보 시트를 띄운다`() = runTest {
        passNickname("홀드왕")
        assertFalse(viewModel.uiState.value.canSubmit)
        viewModel.onConfirmClick()
        viewModel.onConfirmClick()
        viewModel.onArmSpanUnknownToggle()
        assertTrue(viewModel.uiState.value.canSubmit)

        viewModel.onSubmitClick()
        advanceUntilIdle()

        assertTrue(viewModel.uiState.value.showExtraInfoSheet)
        assertEquals("홀드왕", state.nickname)
        assertNull("모르면 서버에 null 로 보낸다", state.bodyProfile?.armSpanCm)
        assertTrue(state.onboarding.completed)
    }

    @Test
    fun `뒤로 가기는 이전 단계를 펼치고 첫 단계에서는 화면을 나간다`() = runTest {
        passNickname("홀드왕")

        assertTrue(viewModel.onBack())
        assertEquals(OnboardingStep.Nickname, viewModel.uiState.value.expanded)
        assertFalse(viewModel.onBack())
    }

    private suspend fun kotlinx.coroutines.test.TestScope.passNickname(nickname: String) {
        viewModel.onNicknameChange(nickname)
        viewModel.onNicknameCheckClick()
        advanceUntilIdle()
        viewModel.onConfirmClick()
    }
}
