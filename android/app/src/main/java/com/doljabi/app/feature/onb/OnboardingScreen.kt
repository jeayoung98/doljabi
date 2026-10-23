package com.doljabi.app.feature.onb

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.tooling.preview.Preview
import androidx.hilt.navigation.compose.hiltViewModel
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.doljabi.app.R
import com.doljabi.app.core.data.model.BodyProfileRange
import com.doljabi.app.core.designsystem.component.DoljabiBottomSheet
import com.doljabi.app.core.designsystem.component.DoljabiCheckCircle
import com.doljabi.app.core.designsystem.component.DoljabiPrimaryButton
import com.doljabi.app.core.designsystem.component.DoljabiRulerPicker
import com.doljabi.app.core.designsystem.component.DoljabiSecondaryButton
import com.doljabi.app.core.designsystem.component.DoljabiTopBar
import com.doljabi.app.core.designsystem.icon.DoljabiIcons
import com.doljabi.app.core.designsystem.theme.DoljabiBorder
import com.doljabi.app.core.designsystem.theme.DoljabiColor
import com.doljabi.app.core.designsystem.theme.DoljabiFontSize
import com.doljabi.app.core.designsystem.theme.DoljabiRadius
import com.doljabi.app.core.designsystem.theme.DoljabiSize
import com.doljabi.app.core.designsystem.theme.DoljabiSpacing
import com.doljabi.app.core.designsystem.theme.DoljabiTheme
import java.util.Locale

// ONB-001 기본 정보 (S15P31A203-120). 저장을 마치면 ONB-001-(001) 추가 정보 권유 시트를 띄운다
@Composable
fun OnboardingRoute(
    onLaterClick: () -> Unit,
    onNowClick: () -> Unit,
    modifier: Modifier = Modifier,
    viewModel: OnboardingViewModel = hiltViewModel()
) {
    val uiState by viewModel.uiState.collectAsStateWithLifecycle()

    // 펼친 단계가 첫 단계가 아니면 뒤로 가기 = 이전 단계 (스크린 패스 ONB-001)
    BackHandler(enabled = uiState.expanded != OnboardingStep.Nickname) {
        viewModel.onBack()
    }

    Box(modifier = modifier) {
        OnboardingScreen(
            uiState = uiState,
            actions = OnboardingActions(
                onBackClick = { viewModel.onBack() },
                onStepClick = viewModel::onStepClick,
                onNicknameChange = viewModel::onNicknameChange,
                onNicknameCheckClick = viewModel::onNicknameCheckClick,
                onHeightChange = viewModel::onHeightChange,
                onWeightChange = viewModel::onWeightChange,
                onArmSpanChange = viewModel::onArmSpanChange,
                onArmSpanUnknownToggle = viewModel::onArmSpanUnknownToggle,
                onConfirmClick = viewModel::onConfirmClick,
                onSubmitClick = viewModel::onSubmitClick
            )
        )
        if (uiState.showExtraInfoSheet) {
            // 끌어내리거나 바깥을 눌러 닫으면 나중에와 같다
            DoljabiBottomSheet(onDismissRequest = onLaterClick) {
                ExtraInfoSheetContent(
                    onLaterClick = { hideThen(onLaterClick) },
                    onNowClick = { hideThen(onNowClick) }
                )
            }
        }
    }
}

// 화면의 모든 이벤트. 매개변수가 많아 한데 묶었다
data class OnboardingActions(
    val onBackClick: () -> Unit,
    val onStepClick: (OnboardingStep) -> Unit,
    val onNicknameChange: (String) -> Unit,
    val onNicknameCheckClick: () -> Unit,
    val onHeightChange: (Double) -> Unit,
    val onWeightChange: (Double) -> Unit,
    val onArmSpanChange: (Double) -> Unit,
    val onArmSpanUnknownToggle: () -> Unit,
    val onConfirmClick: () -> Unit,
    val onSubmitClick: () -> Unit
)

@Composable
fun OnboardingScreen(
    uiState: OnboardingUiState,
    actions: OnboardingActions,
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier
            .fillMaxSize()
            .background(DoljabiColor.Background)
            .systemBarsPadding()
            .imePadding()
    ) {
        DoljabiTopBar(
            onBackClick = if (uiState.expanded != OnboardingStep.Nickname) {
                actions.onBackClick
            } else {
                null
            }
        )
        Text(
            text = stringResource(R.string.onb_title),
            modifier = Modifier.padding(horizontal = DoljabiSpacing.Xxl),
            style = MaterialTheme.typography.headlineSmall
        )
        // 아래 버튼 영역이 내용 위에 겹쳐 떠 있다. 버튼 높이만큼 아래 여백을 줘서 끝까지 올려 볼 수 있게 한다
        var footerHeightPx by remember { mutableIntStateOf(0) }
        val footerHeight = with(LocalDensity.current) { footerHeightPx.toDp() }
        Box(modifier = Modifier.weight(1f)) {
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .verticalScroll(rememberScrollState())
                    .padding(horizontal = DoljabiSpacing.Xxl)
                    .padding(top = DoljabiSpacing.Xxl, bottom = footerHeight)
            ) {
                HorizontalDivider(thickness = DoljabiBorder.Thin, color = DoljabiColor.Border)
                OnboardingStep.entries.forEach { step ->
                    StepSection(
                        step = step,
                        uiState = uiState,
                        onHeaderClick = { actions.onStepClick(step) }
                    ) {
                        when (step) {
                            OnboardingStep.Nickname -> NicknameContent(uiState, actions)

                            OnboardingStep.Height -> NumberContent(
                                value = uiState.heightCm,
                                unitRes = R.string.onb_unit_cm,
                                range = BodyProfileRange.HEIGHT_CM,
                                onValueChange = actions.onHeightChange
                            )

                            OnboardingStep.Weight -> NumberContent(
                                value = uiState.weightKg,
                                unitRes = R.string.onb_unit_kg,
                                range = BodyProfileRange.WEIGHT_KG,
                                onValueChange = actions.onWeightChange
                            )

                            OnboardingStep.ArmSpan -> ArmSpanContent(uiState, actions)
                        }
                        if (step != OnboardingStep.ArmSpan) {
                            DoljabiSecondaryButton(
                                text = stringResource(R.string.onb_confirm),
                                onClick = actions.onConfirmClick,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(vertical = DoljabiSpacing.Lg),
                                enabled = step != OnboardingStep.Nickname ||
                                    uiState.nicknameCheck == NicknameCheckState.Available
                            )
                        }
                    }
                    HorizontalDivider(thickness = DoljabiBorder.Thin, color = DoljabiColor.Border)
                }
            }
            // 위로 갈수록 투명해지는 흰 그라데이션. 버튼 뒤로 내용이 살짝 비쳐 더 있다는 걸 알 수 있다
            Column(
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .fillMaxWidth()
                    .onSizeChanged { footerHeightPx = it.height }
                    .background(FooterGradient)
                    // 버튼 위로 흐려지는 구간
                    .padding(top = FooterFadeHeight)
            ) {
                if (uiState.hasError) {
                    Text(
                        text = stringResource(R.string.onb_error),
                        modifier = Modifier.padding(horizontal = DoljabiSpacing.Xxl),
                        style = MaterialTheme.typography.bodyMedium,
                        color = DoljabiColor.Error
                    )
                }
                DoljabiPrimaryButton(
                    text = stringResource(
                        if (uiState.isSaving) R.string.onb_saving else R.string.onb_submit
                    ),
                    onClick = actions.onSubmitClick,
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(DoljabiSpacing.Lg),
                    enabled = uiState.canSubmit
                )
            }
        }
    }
}

// 위쪽 투명 → 아래쪽 흰색. 투명도 0 의 흰색에서 시작해야 중간이 회색으로 탁해지지 않는다
private val FooterGradient = Brush.verticalGradient(
    0f to DoljabiColor.Background.copy(alpha = 0f),
    0.6f to DoljabiColor.Background
)

private val FooterFadeHeight = DoljabiSpacing.Xxxl * 2

// 팔 길이 "잘 모르겠어요" 옆 괄호 안내
private val HintStyle = SpanStyle(
    color = DoljabiColor.TextSecondary,
    fontSize = DoljabiFontSize.Caption
)

@Composable
private fun StepSection(
    step: OnboardingStep,
    uiState: OnboardingUiState,
    onHeaderClick: () -> Unit,
    modifier: Modifier = Modifier,
    content: @Composable ColumnScope.() -> Unit
) {
    val isExpanded = uiState.expanded == step
    Column(modifier = modifier) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .height(DoljabiSize.ListRow)
                .clickable(enabled = !isExpanded, role = Role.Button, onClick = onHeaderClick),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = stringResource(step.labelRes),
                modifier = Modifier.weight(1f),
                style = MaterialTheme.typography.bodyLarge,
                fontWeight = if (isExpanded) FontWeight.Bold else FontWeight.Medium
            )
            if (!isExpanded) {
                val summary = stepSummary(step, uiState)
                Text(
                    text = summary ?: stringResource(R.string.onb_input),
                    modifier = Modifier.padding(end = DoljabiSpacing.Md),
                    style = MaterialTheme.typography.bodyMedium,
                    color = if (summary == null) {
                        DoljabiColor.TextSecondary
                    } else {
                        DoljabiColor.TextPrimary
                    }
                )
            }
            Icon(
                imageVector = DoljabiIcons.Back,
                contentDescription = null,
                // 뒤로 아이콘을 돌려 펼침(위) · 접힘(아래) 표시로 쓴다
                modifier = Modifier
                    .size(DoljabiSize.ButtonIcon)
                    .rotate(if (isExpanded) EXPANDED_ROTATION else COLLAPSED_ROTATION),
                tint = if (isExpanded) DoljabiColor.TextPrimary else DoljabiColor.TextSecondary
            )
        }
        if (isExpanded) content()
    }
}

@Composable
private fun stepSummary(step: OnboardingStep, uiState: OnboardingUiState): String? {
    val visible = step in uiState.confirmed ||
        (step == OnboardingStep.ArmSpan && uiState.expanded == step)
    if (!visible) return null
    return when (step) {
        OnboardingStep.Nickname -> uiState.nickname.trim()

        OnboardingStep.Height ->
            stringResource(R.string.onb_value_cm, formatValue(uiState.heightCm))

        OnboardingStep.Weight ->
            stringResource(R.string.onb_value_kg, formatValue(uiState.weightKg))

        OnboardingStep.ArmSpan -> if (uiState.armSpanUnknown) {
            stringResource(R.string.onb_arm_span_unknown)
        } else {
            stringResource(R.string.onb_value_cm, formatValue(uiState.armSpanCm))
        }
    }
}

@Composable
private fun ColumnScope.NicknameContent(uiState: OnboardingUiState, actions: OnboardingActions) {
    Row(
        modifier = Modifier.padding(top = DoljabiSpacing.Xs, bottom = DoljabiSpacing.Md),
        verticalAlignment = Alignment.CenterVertically
    ) {
        BasicTextField(
            value = uiState.nickname,
            onValueChange = actions.onNicknameChange,
            modifier = Modifier.weight(1f),
            textStyle = MaterialTheme.typography.headlineSmall.copy(
                color = DoljabiColor.TextPrimary
            ),
            singleLine = true,
            keyboardOptions = KeyboardOptions(imeAction = ImeAction.Done),
            cursorBrush = SolidColor(DoljabiColor.Primary)
        )
        NicknameCheckButton(state = uiState.nicknameCheck, onClick = actions.onNicknameCheckClick)
    }
    HorizontalDivider(thickness = DoljabiBorder.Thick, color = DoljabiColor.Primary)
    Text(
        text = stringResource(nicknameMessageRes(uiState.nicknameCheck)),
        modifier = Modifier.padding(top = DoljabiSpacing.Sm),
        style = MaterialTheme.typography.bodySmall,
        color = when (uiState.nicknameCheck) {
            NicknameCheckState.Duplicated,
            NicknameCheckState.InvalidFormat,
            NicknameCheckState.Failed -> DoljabiColor.Error

            else -> DoljabiColor.TextSecondary
        }
    )
}

private fun nicknameMessageRes(state: NicknameCheckState): Int = when (state) {
    NicknameCheckState.Idle, NicknameCheckState.Checking -> R.string.onb_nickname_hint
    NicknameCheckState.Available -> R.string.onb_nickname_available
    NicknameCheckState.Duplicated -> R.string.onb_nickname_duplicated
    NicknameCheckState.InvalidFormat -> R.string.onb_nickname_invalid
    NicknameCheckState.Failed -> R.string.onb_nickname_failed
}

// 중복 확인 버튼 · 확인됨 표시
@Composable
private fun NicknameCheckButton(
    state: NicknameCheckState,
    onClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    val isAvailable = state == NicknameCheckState.Available
    Row(
        modifier = modifier
            .height(DoljabiSize.Chip)
            .background(
                color = if (isAvailable) DoljabiColor.Border else DoljabiColor.Primary,
                shape = RoundedCornerShape(DoljabiRadius.Sm)
            )
            .clickable(
                enabled = !isAvailable && state != NicknameCheckState.Checking,
                role = Role.Button,
                onClick = onClick
            )
            .padding(horizontal = DoljabiSpacing.Md),
        verticalAlignment = Alignment.CenterVertically
    ) {
        when {
            state == NicknameCheckState.Checking -> CircularProgressIndicator(
                modifier = Modifier.size(DoljabiSize.CheckIcon),
                color = DoljabiColor.OnPrimary,
                strokeWidth = DoljabiBorder.Thick
            )

            isAvailable -> {
                Icon(
                    imageVector = DoljabiIcons.Check,
                    contentDescription = null,
                    modifier = Modifier.size(DoljabiSize.CheckIcon),
                    tint = DoljabiColor.TextPrimary
                )
                Text(
                    text = stringResource(R.string.onb_nickname_checked),
                    modifier = Modifier.padding(start = DoljabiSpacing.Xs),
                    style = MaterialTheme.typography.labelMedium,
                    color = DoljabiColor.TextPrimary
                )
            }

            else -> Text(
                text = stringResource(R.string.onb_nickname_check),
                style = MaterialTheme.typography.labelMedium,
                color = DoljabiColor.OnPrimary
            )
        }
    }
}

@Composable
private fun ColumnScope.NumberContent(
    value: Double,
    unitRes: Int,
    range: ClosedFloatingPointRange<Double>,
    onValueChange: (Double) -> Unit,
    enabled: Boolean = true
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.Center,
        verticalAlignment = Alignment.Bottom
    ) {
        Text(
            text = formatValue(value),
            style = MaterialTheme.typography.displaySmall,
            color = if (enabled) DoljabiColor.TextPrimary else DoljabiColor.TextSecondary
        )
        Text(
            text = stringResource(unitRes),
            modifier = Modifier.padding(start = DoljabiSpacing.Xs, bottom = DoljabiSpacing.Xs),
            style = MaterialTheme.typography.bodyMedium,
            color = DoljabiColor.TextSecondary
        )
    }
    DoljabiRulerPicker(
        value = value,
        onValueChange = onValueChange,
        range = range,
        modifier = Modifier.padding(top = DoljabiSpacing.Md),
        enabled = enabled
    )
}

@Composable
private fun ColumnScope.ArmSpanContent(uiState: OnboardingUiState, actions: OnboardingActions) {
    Row(
        modifier = Modifier
            .clickable(role = Role.Checkbox, onClick = actions.onArmSpanUnknownToggle)
            .padding(vertical = DoljabiSpacing.Sm),
        verticalAlignment = Alignment.CenterVertically
    ) {
        DoljabiCheckCircle(checked = uiState.armSpanUnknown)
        val label = stringResource(R.string.onb_arm_span_unknown)
        val hint = stringResource(R.string.onb_arm_span_unknown_hint)
        Text(
            // 괄호 안내는 더 작고 연하게
            text = buildAnnotatedString {
                append(label)
                append(" ")
                withStyle(HintStyle) { append(hint) }
            },
            modifier = Modifier.padding(start = DoljabiSpacing.Sm),
            style = MaterialTheme.typography.bodyMedium
        )
    }
    NumberContent(
        value = uiState.displayedArmSpanCm,
        unitRes = R.string.onb_unit_cm,
        range = BodyProfileRange.ARM_SPAN_CM,
        onValueChange = actions.onArmSpanChange,
        enabled = !uiState.armSpanUnknown
    )
    Box(modifier = Modifier.height(DoljabiSpacing.Lg))
}

private val OnboardingStep.labelRes: Int
    get() = when (this) {
        OnboardingStep.Nickname -> R.string.onb_nickname
        OnboardingStep.Height -> R.string.onb_height
        OnboardingStep.Weight -> R.string.onb_weight
        OnboardingStep.ArmSpan -> R.string.onb_arm_span
    }

private fun formatValue(value: Double): String = String.format(Locale.ROOT, "%.1f", value)

private const val EXPANDED_ROTATION = 90f
private const val COLLAPSED_ROTATION = -90f

private val PreviewActions = OnboardingActions(
    onBackClick = {},
    onStepClick = {},
    onNicknameChange = {},
    onNicknameCheckClick = {},
    onHeightChange = {},
    onWeightChange = {},
    onArmSpanChange = {},
    onArmSpanUnknownToggle = {},
    onConfirmClick = {},
    onSubmitClick = {}
)

@Preview(showBackground = true)
@Composable
private fun OnboardingNicknamePreview() {
    DoljabiTheme {
        OnboardingScreen(
            uiState = OnboardingUiState(
                nickname = "초보클라이머",
                nicknameCheck = NicknameCheckState.Available
            ),
            actions = PreviewActions
        )
    }
}

@Preview(showBackground = true)
@Composable
private fun OnboardingHeightPreview() {
    DoljabiTheme {
        OnboardingScreen(
            uiState = OnboardingUiState(
                expanded = OnboardingStep.Height,
                confirmed = setOf(OnboardingStep.Nickname),
                nickname = "초보클라이머",
                nicknameCheck = NicknameCheckState.Available,
                heightCm = 172.0
            ),
            actions = PreviewActions
        )
    }
}

@Preview(showBackground = true)
@Composable
private fun OnboardingArmSpanPreview() {
    DoljabiTheme {
        OnboardingScreen(
            uiState = OnboardingUiState(
                expanded = OnboardingStep.ArmSpan,
                confirmed = setOf(
                    OnboardingStep.Nickname,
                    OnboardingStep.Height,
                    OnboardingStep.Weight
                ),
                nickname = "초보클라이머",
                nicknameCheck = NicknameCheckState.Available,
                heightCm = 172.0,
                armSpanUnknown = true
            ),
            actions = PreviewActions
        )
    }
}
