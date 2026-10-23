package com.doljabi.app.feature.onb

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.doljabi.app.core.data.model.BasicBodyProfile
import com.doljabi.app.core.data.model.BodyProfileRange
import com.doljabi.app.core.data.model.NicknameRule
import com.doljabi.app.core.data.model.NicknameUnavailableReason
import com.doljabi.app.core.data.repository.BodyProfileRepository
import com.doljabi.app.core.data.repository.UserRepository
import com.doljabi.app.core.network.ApiException
import com.doljabi.app.core.network.ErrorCode
import dagger.hilt.android.lifecycle.HiltViewModel
import javax.inject.Inject
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

@HiltViewModel
class OnboardingViewModel @Inject constructor(
    private val userRepository: UserRepository,
    private val bodyProfileRepository: BodyProfileRepository
) : ViewModel() {

    private val _uiState = MutableStateFlow(OnboardingUiState())
    val uiState: StateFlow<OnboardingUiState> = _uiState.asStateFlow()

    fun onNicknameChange(nickname: String) {
        if (nickname.length > NicknameRule.MAX_LENGTH) return
        _uiState.update {
            it.copy(
                nickname = nickname,
                nicknameCheck = NicknameCheckState.Idle,
                confirmed = it.confirmed - OnboardingStep.Nickname
            )
        }
    }

    fun onNicknameCheckClick() {
        val nickname = _uiState.value.nickname.trim()
        if (!NicknameRule.PATTERN.matches(nickname)) {
            _uiState.update { it.copy(nicknameCheck = NicknameCheckState.InvalidFormat) }
            return
        }
        _uiState.update { it.copy(nicknameCheck = NicknameCheckState.Checking) }
        viewModelScope.launch {
            val result = try {
                val check = userRepository.checkNickname(nickname)
                when {
                    check.available -> NicknameCheckState.Available

                    check.reason == NicknameUnavailableReason.Duplicated ->
                        NicknameCheckState.Duplicated

                    else -> NicknameCheckState.InvalidFormat
                }
            } catch (e: ApiException) {
                NicknameCheckState.Failed
            }
            _uiState.update { it.copy(nicknameCheck = result) }
        }
    }

    fun onHeightChange(value: Double) {
        _uiState.update { it.copy(heightCm = value.coerceIn(BodyProfileRange.HEIGHT_CM)) }
    }

    fun onWeightChange(value: Double) {
        _uiState.update { it.copy(weightKg = value.coerceIn(BodyProfileRange.WEIGHT_KG)) }
    }

    fun onArmSpanChange(value: Double) {
        _uiState.update { it.copy(armSpanCm = value.coerceIn(BodyProfileRange.ARM_SPAN_CM)) }
    }

    fun onArmSpanUnknownToggle() {
        _uiState.update {
            // 모름을 끄면 키와 같은 값에서 시작한다
            it.copy(armSpanUnknown = !it.armSpanUnknown, armSpanCm = it.heightCm)
        }
    }

    // 펼친 단계의 확인 → 접고 다음 단계를 펼친다
    fun onConfirmClick() {
        val state = _uiState.value
        val step = state.expanded
        if (step == OnboardingStep.Nickname &&
            state.nicknameCheck != NicknameCheckState.Available
        ) {
            return
        }
        val next = OnboardingStep.entries.getOrNull(step.ordinal + 1) ?: return
        _uiState.update {
            it.copy(
                confirmed = it.confirmed + step,
                expanded = next,
                // 팔 길이를 처음 펼칠 때는 키에서 시작한다
                armSpanCm = if (next == OnboardingStep.ArmSpan && step == OnboardingStep.Weight) {
                    it.heightCm
                } else {
                    it.armSpanCm
                }
            )
        }
    }

    // 접힌 단계를 눌러 다시 펼친다. 아직 순서가 오지 않은 단계는 펼치지 않는다
    fun onStepClick(step: OnboardingStep) {
        _uiState.update {
            val reachable = step in it.confirmed || step.ordinal <= it.expanded.ordinal
            if (reachable) it.copy(expanded = step) else it
        }
    }

    // 뒤로 가기: 이전 단계를 펼친다. 첫 단계면 false 를 돌려 화면을 나가게 한다
    fun onBack(): Boolean {
        val previous = OnboardingStep.entries.getOrNull(_uiState.value.expanded.ordinal - 1)
            ?: return false
        _uiState.update { it.copy(expanded = previous) }
        return true
    }

    // 오르러 가기 → 닉네임과 기본 정보를 저장하고 추가 정보 권유 시트를 띄운다
    fun onSubmitClick() {
        val state = _uiState.value
        if (!state.canSubmit) return
        _uiState.update { it.copy(isSaving = true, hasError = false) }
        viewModelScope.launch {
            try {
                userRepository.setNickname(state.nickname.trim())
                bodyProfileRepository.saveBasic(
                    BasicBodyProfile(
                        heightCm = state.heightCm,
                        weightKg = state.weightKg,
                        armSpanCm = if (state.armSpanUnknown) null else state.armSpanCm
                    )
                )
                _uiState.update { it.copy(isSaving = false, showExtraInfoSheet = true) }
            } catch (e: ApiException.Server) {
                _uiState.update { it.withSaveError(e.code) }
            } catch (e: ApiException) {
                _uiState.update { it.copy(isSaving = false, hasError = true) }
            }
        }
    }

    // 닉네임이 그사이 다른 사람에게 쓰였으면 닉네임 단계를 다시 펼친다
    private fun OnboardingUiState.withSaveError(code: String): OnboardingUiState = when (code) {
        ErrorCode.NICKNAME_DUPLICATED -> copy(
            isSaving = false,
            nicknameCheck = NicknameCheckState.Duplicated,
            confirmed = confirmed - OnboardingStep.Nickname,
            expanded = OnboardingStep.Nickname
        )

        ErrorCode.INVALID_NICKNAME -> copy(
            isSaving = false,
            nicknameCheck = NicknameCheckState.InvalidFormat,
            confirmed = confirmed - OnboardingStep.Nickname,
            expanded = OnboardingStep.Nickname
        )

        else -> copy(isSaving = false, hasError = true)
    }
}
