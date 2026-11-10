package com.doljabi.app.feature.set

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.core.designsystem.component.PlaceholderAction
import com.doljabi.app.core.designsystem.component.PlaceholderScreen
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// SET-005 레벨 자동 인식. 자리 표시 화면 (S15P31A203-111), 범위 미정
@Composable
fun LevelScreen(
    onRegisterClick: () -> Unit,
    onBackClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    PlaceholderScreen(
        screenId = "SET-005",
        title = "레벨 자동 인식",
        modifier = modifier,
        onBackClick = onBackClick
    ) {
        PlaceholderAction(text = "문제 등록 → 문제 페이지", onClick = onRegisterClick)
    }
}

@Preview(showBackground = true)
@Composable
private fun LevelScreenPreview() {
    DoljabiTheme {
        LevelScreen(
            onRegisterClick = {},
            onBackClick = {}
        )
    }
}
