package com.doljabi.app.feature.arc

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.core.designsystem.component.PlaceholderAction
import com.doljabi.app.core.designsystem.component.PlaceholderScreen
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// ARC-002 문제 상세. 자리 표시 화면 (S15P31A203-111), 실제 화면은 S15P31A203-144 에서 만든다
@Composable
fun ProblemDetailScreen(
    onVideoClick: () -> Unit,
    onRetryClick: () -> Unit,
    onBackClick: () -> Unit,
    onMyClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    PlaceholderScreen(
        screenId = "ARC-002",
        title = "문제 상세",
        modifier = modifier,
        onBackClick = onBackClick,
        onMyClick = onMyClick
    ) {
        PlaceholderAction(text = "시도 영상 → 영상 전체 보기", onClick = onVideoClick)
        PlaceholderAction(text = "다시 오르기 → 문제 페이지", onClick = onRetryClick)
    }
}

@Preview(showBackground = true)
@Composable
private fun ProblemDetailScreenPreview() {
    DoljabiTheme {
        ProblemDetailScreen(
            onVideoClick = {},
            onRetryClick = {},
            onBackClick = {},
            onMyClick = {}
        )
    }
}
