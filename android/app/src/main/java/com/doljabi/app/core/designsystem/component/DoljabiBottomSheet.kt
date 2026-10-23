package com.doljabi.app.core.designsystem.component

import androidx.activity.compose.BackHandler
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.ExitTransition
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.MutableTransitionState
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.slideInVertically
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.Orientation
import androidx.compose.foundation.gestures.draggable
import androidx.compose.foundation.gestures.rememberDraggableState
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.Stable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.IntOffset
import com.doljabi.app.core.designsystem.theme.DoljabiColor
import com.doljabi.app.core.designsystem.theme.DoljabiPadding
import com.doljabi.app.core.designsystem.theme.DoljabiRadius
import com.doljabi.app.core.designsystem.theme.DoljabiSize
import com.doljabi.app.core.designsystem.theme.DoljabiSpacing
import com.doljabi.app.core.designsystem.theme.DoljabiTheme
import kotlin.math.roundToInt
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.launch

private val SheetShape = RoundedCornerShape(topStart = DoljabiRadius.Xl, topEnd = DoljabiRadius.Xl)

// 시트 규칙: 시트를 닫거나 시트에서 다른 화면으로 갈 때는 반드시 시트를 끝까지 내린 뒤에 다음 동작을 한다
// - 바깥 누르기 · 뒤로 가기 · 끌어내리기 → 내린 뒤 onDismissRequest
// - 시트 안 버튼 → content 안에서 hideThen { ... } 으로 감싼다
// - ViewModel 결과로 이동할 때 → 화면에서 sheetState.hide() 를 기다린 뒤 이동한다
@Stable
class DoljabiSheetState internal constructor() {
    internal val offset = Animatable(0f)
    internal val scrimAlpha = Animatable(1f)
    internal var height by mutableIntStateOf(0)
    internal var isHiding by mutableStateOf(false)

    // 시트를 아래로 끝까지 내린다. 다 내려간 뒤에 돌아온다. 시트가 없으면 바로 돌아온다
    suspend fun hide() {
        if (height == 0) return
        isHiding = true
        coroutineScope {
            launch { scrimAlpha.animateTo(0f, tween(HIDE_DURATION_MS)) }
            offset.animateTo(height.toFloat(), tween(HIDE_DURATION_MS))
        }
    }

    // 시트가 다시 열릴 때 처음 상태로 되돌린다
    internal suspend fun reset() {
        isHiding = false
        offset.snapTo(0f)
        scrimAlpha.snapTo(1f)
    }
}

@Composable
fun rememberDoljabiSheetState(): DoljabiSheetState = remember { DoljabiSheetState() }

// 시트 내용의 스코프. 화면 이동 · 닫기는 hideThen 으로 감싼다
@Stable
interface DoljabiSheetScope : ColumnScope {
    fun hideThen(action: () -> Unit)
}

private class DoljabiSheetScopeImpl(
    columnScope: ColumnScope,
    private val onHideThen: (() -> Unit) -> Unit
) : DoljabiSheetScope,
    ColumnScope by columnScope {
    override fun hideThen(action: () -> Unit) = onHideThen(action)
}

// 흰 바텀 시트 (모달). 뒤가 어두워지고, 아래로 끌거나 바깥 · 뒤로 가기를 누르면 닫힌다
// LGN-001-(002) 약관 동의, LGN-001-(003) 권한 거부, ONB-001-(001) 추가 정보 권유
// Material ModalBottomSheet 는 별도 창(Dialog)이라 화면 이동과 시트 닫힘 순서를 맞출 수 없어 화면 안에 직접 그린다
// 화면 전체를 덮어야 하므로 화면 최상단 Box 의 마지막 자식으로 둔다
@Composable
fun DoljabiBottomSheet(
    onDismissRequest: () -> Unit,
    modifier: Modifier = Modifier,
    sheetState: DoljabiSheetState = rememberDoljabiSheetState(),
    content: @Composable DoljabiSheetScope.() -> Unit
) {
    val currentOnDismissRequest by rememberUpdatedState(onDismissRequest)
    val scope = rememberCoroutineScope()
    // 내리는 중에 또 누르면 무시한다 (두 번 이동 방지)
    val hideThen: (() -> Unit) -> Unit = remember(sheetState, scope) {
        { action ->
            if (!sheetState.isHiding) {
                sheetState.isHiding = true
                scope.launch {
                    sheetState.hide()
                    action()
                }
            }
        }
    }
    val dismiss = { hideThen { currentOnDismissRequest() } }

    LaunchedEffect(sheetState) { sheetState.reset() }
    // 시트가 사라지면 높이를 0 으로 둬서, 시트 없이 hide() 를 불러도 바로 돌아오게 한다
    DisposableEffect(sheetState) {
        onDispose { sheetState.height = 0 }
    }
    BackHandler { dismiss() }

    // 처음 그려질 때 아래에서 올라온다
    val visibleState = remember { MutableTransitionState(false).apply { targetState = true } }

    Box(modifier = modifier.fillMaxSize()) {
        AnimatedVisibility(
            visibleState = visibleState,
            enter = fadeIn(),
            exit = ExitTransition.None
        ) {
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .graphicsLayer { alpha = sheetState.scrimAlpha.value }
                    .background(ScrimColor)
                    .clickable(interactionSource = null, indication = null, onClick = dismiss)
            )
        }
        AnimatedVisibility(
            visibleState = visibleState,
            modifier = Modifier.align(Alignment.BottomCenter),
            enter = slideInVertically { fullHeight -> fullHeight },
            exit = ExitTransition.None
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .onSizeChanged { sheetState.height = it.height }
                    .offset { IntOffset(x = 0, y = sheetState.offset.value.roundToInt()) }
                    .draggable(
                        orientation = Orientation.Vertical,
                        enabled = !sheetState.isHiding,
                        state = rememberDraggableState { delta ->
                            scope.launch {
                                val next = (sheetState.offset.value + delta).coerceAtLeast(0f)
                                sheetState.offset.snapTo(next)
                            }
                        },
                        onDragStopped = { velocity ->
                            val limit = sheetState.height * DISMISS_DRAG_FRACTION
                            if (sheetState.offset.value > limit || velocity > DISMISS_VELOCITY) {
                                dismiss()
                            } else {
                                sheetState.offset.animateTo(0f)
                            }
                        }
                    )
                    .background(DoljabiColor.OnPrimary, SheetShape)
                    .navigationBarsPadding()
            ) {
                SheetHandle(
                    color = DoljabiColor.Border,
                    modifier = Modifier.align(Alignment.CenterHorizontally)
                )
                CompositionLocalProvider(LocalContentColor provides DoljabiColor.TextPrimary) {
                    Column(
                        modifier = Modifier.padding(
                            start = DoljabiPadding.Screen,
                            end = DoljabiPadding.Screen,
                            bottom = DoljabiSpacing.Xxxl
                        )
                    ) {
                        DoljabiSheetScopeImpl(columnScope = this, onHideThen = hideThen).content()
                    }
                }
            }
        }
    }
}

private val ScrimColor = DoljabiColor.Primary.copy(alpha = 0.4f)

// 시트 높이의 이 비율보다 더 끌어내리거나, 이 속도(px/s)보다 빠르게 내리면 닫는다
private const val DISMISS_DRAG_FRACTION = 0.3f
private const val DISMISS_VELOCITY = 1_000f

// 시트를 끝까지 내리는 시간
private const val HIDE_DURATION_MS = 200

// 카메라 · 영상 위에 깔리는 반투명 검정 시트 (모달 아님). 화면 아래에 붙여서 쓴다
// SET-003 색 선택, SET-004 홀드 선택, FDB-003 피드백 결과
// v7 은 뒤를 흐리게(blur) 했지만 Compose 에서 뒤 배경 흐림은 따로 구현이 필요해서, 지금은 불투명도만 높였다
@Composable
fun DoljabiGlassSheet(modifier: Modifier = Modifier, content: @Composable ColumnScope.() -> Unit) {
    Column(
        modifier = modifier
            .fillMaxWidth()
            .background(GlassSheetColor, SheetShape)
    ) {
        SheetHandle(
            color = DoljabiColor.OnPrimary.copy(alpha = 0.55f),
            modifier = Modifier.align(Alignment.CenterHorizontally)
        )
        Column(
            modifier = Modifier.padding(
                start = DoljabiPadding.Screen,
                end = DoljabiPadding.Screen,
                bottom = DoljabiSpacing.Xxl
            ),
            content = content
        )
    }
}

private val GlassSheetColor = DoljabiColor.Primary.copy(alpha = 0.72f)

@Composable
private fun SheetHandle(color: Color, modifier: Modifier = Modifier) {
    Box(
        modifier = modifier
            .padding(vertical = DoljabiSpacing.Md)
            .size(width = DoljabiSize.SheetHandleWidth, height = DoljabiSize.SheetHandleHeight)
            .background(color, RoundedCornerShape(DoljabiRadius.Full))
    )
}

@Preview(showBackground = true, backgroundColor = 0xFF888888, widthDp = 360)
@Composable
private fun GlassSheetPreview() {
    DoljabiTheme {
        DoljabiGlassSheet {
            Text(
                text = "STEP 1",
                style = MaterialTheme.typography.labelSmall,
                color = DoljabiColor.OnPrimary.copy(alpha = 0.6f)
            )
            Text(
                text = "오른발을 빨강 홀드에 올려요",
                style = MaterialTheme.typography.titleLarge,
                color = DoljabiColor.OnPrimary
            )
        }
    }
}
