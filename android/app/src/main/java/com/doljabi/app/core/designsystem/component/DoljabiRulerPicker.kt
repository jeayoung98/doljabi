package com.doljabi.app.core.designsystem.component

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.Orientation
import androidx.compose.foundation.gestures.draggable
import androidx.compose.foundation.gestures.rememberDraggableState
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableDoubleStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.dp
import com.doljabi.app.core.designsystem.theme.DoljabiColor
import com.doljabi.app.core.designsystem.theme.DoljabiPadding
import com.doljabi.app.core.designsystem.theme.DoljabiSpacing
import com.doljabi.app.core.designsystem.theme.DoljabiTheme
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.roundToLong

// 눈금자 숫자 선택기 (ONB-001 키 · 몸무게 · 팔 길이, BDY-001 수정). 좌우로 끌어서 값을 고른다
// 눈금 1칸 = 1, 10칸마다 큰 눈금과 숫자. 값은 0.1 단위로 돌려준다. 가운데 검정 막대가 현재 값
@Composable
fun DoljabiRulerPicker(
    value: Double,
    onValueChange: (Double) -> Unit,
    range: ClosedFloatingPointRange<Double>,
    modifier: Modifier = Modifier,
    enabled: Boolean = true
) {
    val currentOnValueChange by rememberUpdatedState(onValueChange)
    // 끌기 중의 실제 위치. 0.1 단위로 반올림하기 전 값을 들고 있어야 천천히 끌어도 움직인다
    var position by remember { mutableDoubleStateOf(value) }
    LaunchedEffect(value) {
        if (roundToTenth(position) != value) position = value
    }

    val textMeasurer = rememberTextMeasurer()
    val labelStyle = MaterialTheme.typography.labelSmall.copy(color = DoljabiColor.TextSecondary)
    val tickColor = if (enabled) DoljabiColor.Border else DoljabiColor.Border.copy(alpha = 0.4f)
    val majorColor = if (enabled) DoljabiColor.TextSecondary else DoljabiColor.Border
    val cursorColor = if (enabled) DoljabiColor.Primary else DoljabiColor.Border

    val unitPx = with(LocalDensity.current) { TickSpacing.toPx() }.toDouble()
    val dragState = rememberDraggableState { delta ->
        position = (position - delta / unitPx).coerceIn(range.start, range.endInclusive)
        currentOnValueChange(roundToTenth(position))
    }

    Canvas(
        modifier = modifier
            .fillMaxWidth()
            .height(RulerHeight)
            .semantics { contentDescription = value.toString() }
            .draggable(state = dragState, orientation = Orientation.Horizontal, enabled = enabled)
    ) {
        val centerX = size.width / 2
        val halfUnits = centerX / unitPx
        val first = maxOf(ceil(range.start), floor(position - halfUnits)).toLong()
        val last = minOf(floor(range.endInclusive), ceil(position + halfUnits)).toLong()

        for (tick in first..last) {
            val x = (centerX + (tick - position) * unitPx).toFloat()
            val isMajor = tick % MAJOR_EVERY == 0L
            val height = if (isMajor) MajorTickHeight.toPx() else MinorTickHeight.toPx()
            drawLine(
                color = if (isMajor) majorColor else tickColor,
                start = Offset(x, 0f),
                end = Offset(x, height),
                strokeWidth = TickWidth.toPx()
            )
            if (isMajor) {
                val label = textMeasurer.measure(tick.toString(), labelStyle)
                drawText(
                    textLayoutResult = label,
                    topLeft = Offset(x - label.size.width / 2f, height + LabelGap.toPx())
                )
            }
        }

        val cursorWidth = CursorWidth.toPx()
        drawRoundRect(
            color = cursorColor,
            topLeft = Offset(centerX - cursorWidth / 2, 0f),
            size = Size(cursorWidth, CursorHeight.toPx()),
            cornerRadius = CornerRadius(cursorWidth / 2)
        )
    }
}

private fun roundToTenth(value: Double): Double = (value * 10).roundToLong() / 10.0

// v7 눈금자 치수. 이 컴포넌트 안에서만 쓰는 값이라 토큰에 넣지 않았다
private val RulerHeight = 52.dp
private val TickSpacing = DoljabiSpacing.Md
private val TickWidth = 1.5.dp
private val MinorTickHeight = 18.dp
private val MajorTickHeight = 28.dp
private val LabelGap = 3.dp
private val CursorWidth = 3.dp
private val CursorHeight = 38.dp
private const val MAJOR_EVERY = 10L

@Preview(showBackground = true, widthDp = 360)
@Composable
private fun RulerPickerPreview() {
    DoljabiTheme {
        Column(modifier = Modifier.padding(vertical = DoljabiPadding.Screen)) {
            Text(text = "172.0 cm", modifier = Modifier.padding(start = DoljabiPadding.Screen))
            DoljabiRulerPicker(value = 172.0, onValueChange = {}, range = 100.0..250.0)
        }
    }
}
