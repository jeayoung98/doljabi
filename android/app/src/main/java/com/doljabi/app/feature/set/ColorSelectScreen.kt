package com.doljabi.app.feature.set

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.core.designsystem.component.PlaceholderAction
import com.doljabi.app.core.designsystem.component.PlaceholderScreen
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// SET-003 문제 색 선택. 자리 표시 화면 (S15P31A203-111), 실제 화면은 S15P31A203-130 에서 만든다
@Composable
fun ColorSelectScreen(
    onNextClick: () -> Unit,
    onBackClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    PlaceholderScreen(
        screenId = "SET-003",
        title = "문제 색 선택",
        modifier = modifier,
        onBackClick = onBackClick
    ) {
        PlaceholderAction(text = "다음 → 홀드 선택", onClick = onNextClick)
    }
}

@Preview(showBackground = true)
@Composable
private fun ColorSelectScreenPreview() {
    DoljabiTheme {
        ColorSelectScreen(
            onNextClick = {},
            onBackClick = {}
        )
    }
}
