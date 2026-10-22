package com.doljabi.app.feature.prb

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.core.designsystem.component.PlaceholderAction
import com.doljabi.app.core.designsystem.component.PlaceholderScreen
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// PRB-001 문제 페이지. 자리 표시 화면 (S15P31A203-111), 범위 미정
@Composable
fun ProblemScreen(
    onClimbClick: () -> Unit,
    onBackClick: () -> Unit,
    onMyClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    PlaceholderScreen(
        screenId = "PRB-001",
        title = "문제 페이지",
        modifier = modifier,
        onBackClick = onBackClick,
        onMyClick = onMyClick
    ) {
        PlaceholderAction(text = "오르기 → 녹화 대기", onClick = onClimbClick)
    }
}

@Preview(showBackground = true)
@Composable
private fun ProblemScreenPreview() {
    DoljabiTheme {
        ProblemScreen(
            onClimbClick = {},
            onBackClick = {},
            onMyClick = {}
        )
    }
}
