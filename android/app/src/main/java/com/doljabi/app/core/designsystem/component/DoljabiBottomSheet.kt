package com.doljabi.app.core.designsystem.component

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.SheetState
import androidx.compose.material3.Text
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.core.designsystem.theme.DoljabiColor
import com.doljabi.app.core.designsystem.theme.DoljabiPadding
import com.doljabi.app.core.designsystem.theme.DoljabiRadius
import com.doljabi.app.core.designsystem.theme.DoljabiSize
import com.doljabi.app.core.designsystem.theme.DoljabiSpacing
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

private val SheetShape = RoundedCornerShape(topStart = DoljabiRadius.Xl, topEnd = DoljabiRadius.Xl)

// 흰 바텀 시트 (모달). 뒤가 어두워지고, 아래로 끌거나 바깥을 누르면 닫힌다
// LGN-001-(002) 약관 동의, LGN-001-(003) 권한 거부, ONB-001-(001) 추가 정보 권유
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun DoljabiBottomSheet(
    onDismissRequest: () -> Unit,
    modifier: Modifier = Modifier,
    sheetState: SheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true),
    content: @Composable ColumnScope.() -> Unit
) {
    ModalBottomSheet(
        onDismissRequest = onDismissRequest,
        modifier = modifier,
        sheetState = sheetState,
        shape = SheetShape,
        containerColor = DoljabiColor.OnPrimary,
        contentColor = DoljabiColor.TextPrimary,
        dragHandle = { SheetHandle(color = DoljabiColor.Border) }
    ) {
        Column(
            modifier = Modifier.padding(
                start = DoljabiPadding.Screen,
                end = DoljabiPadding.Screen,
                bottom = DoljabiSpacing.Xxxl
            ),
            content = content
        )
    }
}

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
