package com.doljabi.app.feature.arc

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.core.designsystem.component.PlaceholderAction
import com.doljabi.app.core.designsystem.component.PlaceholderScreen
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// ARC-003 영상 전체 보기. 자리 표시 화면 (S15P31A203-111), 실제 화면은 S15P31A203-144 에서 만든다
@Composable
fun VideoScreen(
    onFeedbackClick: () -> Unit,
    onBackClick: () -> Unit,
    onMyClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    PlaceholderScreen(
        screenId = "ARC-003",
        title = "영상 전체 보기",
        modifier = modifier,
        onBackClick = onBackClick,
        onMyClick = onMyClick
    ) {
        PlaceholderAction(text = "피드백 보기 → 피드백 결과", onClick = onFeedbackClick)
    }
}

@Preview(showBackground = true)
@Composable
private fun VideoScreenPreview() {
    DoljabiTheme {
        VideoScreen(
            onFeedbackClick = {},
            onBackClick = {},
            onMyClick = {}
        )
    }
}
