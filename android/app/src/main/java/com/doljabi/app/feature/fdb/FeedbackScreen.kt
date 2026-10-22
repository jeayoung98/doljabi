package com.doljabi.app.feature.fdb

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.core.designsystem.component.PlaceholderAction
import com.doljabi.app.core.designsystem.component.PlaceholderScreen
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// FDB-003 피드백 결과. 자리 표시 화면 (S15P31A203-111), 실제 화면은 S15P31A203-139 에서 만든다
@Composable
fun FeedbackScreen(
    onDoneClick: () -> Unit,
    onRetryClick: () -> Unit,
    onBackClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    PlaceholderScreen(
        screenId = "FDB-003",
        title = "피드백 결과",
        modifier = modifier,
        onBackClick = onBackClick
    ) {
        PlaceholderAction(text = "완료 → 문제 상세", onClick = onDoneClick)
        PlaceholderAction(text = "다시 오르기 → 녹화 대기", onClick = onRetryClick)
    }
}

@Preview(showBackground = true)
@Composable
private fun FeedbackScreenPreview() {
    DoljabiTheme {
        FeedbackScreen(
            onDoneClick = {},
            onRetryClick = {},
            onBackClick = {}
        )
    }
}
