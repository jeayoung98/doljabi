package com.doljabi.app.feature.set

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.core.designsystem.component.PlaceholderAction
import com.doljabi.app.core.designsystem.component.PlaceholderScreen
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// SET-002 홀드 인식. 자리 표시 화면 (S15P31A203-111), 범위 미정
@Composable
fun HoldDetectScreen(
    onDoneClick: () -> Unit,
    onBackClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    PlaceholderScreen(
        screenId = "SET-002",
        title = "홀드 인식",
        modifier = modifier,
        onBackClick = onBackClick
    ) {
        PlaceholderAction(text = "인식 완료 → 색 선택", onClick = onDoneClick)
    }
}

@Preview(showBackground = true)
@Composable
private fun HoldDetectScreenPreview() {
    DoljabiTheme {
        HoldDetectScreen(
            onDoneClick = {},
            onBackClick = {}
        )
    }
}
