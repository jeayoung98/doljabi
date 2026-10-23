package com.doljabi.app.feature.set

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.core.designsystem.component.PlaceholderAction
import com.doljabi.app.core.designsystem.component.PlaceholderScreen
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// SET-004 홀드 선택. 자리 표시 화면 (S15P31A203-111), 범위 미정
@Composable
fun HoldSelectScreen(
    onDoneClick: () -> Unit,
    onBackClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    PlaceholderScreen(
        screenId = "SET-004",
        title = "홀드 선택",
        modifier = modifier,
        onBackClick = onBackClick
    ) {
        PlaceholderAction(text = "완료 → 레벨", onClick = onDoneClick)
    }
}

@Preview(showBackground = true)
@Composable
private fun HoldSelectScreenPreview() {
    DoljabiTheme {
        HoldSelectScreen(
            onDoneClick = {},
            onBackClick = {}
        )
    }
}
