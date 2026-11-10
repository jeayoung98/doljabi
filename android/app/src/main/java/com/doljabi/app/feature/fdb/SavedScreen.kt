package com.doljabi.app.feature.fdb

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.core.designsystem.component.PlaceholderAction
import com.doljabi.app.core.designsystem.component.PlaceholderScreen
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// FDB-001B 자동 저장 완료. 자리 표시 화면 (S15P31A203-111), 실제 화면은 S15P31A203-142 에서 만든다
@Composable
fun SavedScreen(
    onNextPoseClick: () -> Unit,
    onRetryClick: () -> Unit,
    onBackClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    PlaceholderScreen(
        screenId = "FDB-001B",
        title = "자동 저장 완료",
        modifier = modifier,
        onBackClick = onBackClick
    ) {
        PlaceholderAction(text = "다음 자세 추천 → 분석", onClick = onNextPoseClick)
        PlaceholderAction(text = "다시 오르기 → 녹화 대기", onClick = onRetryClick)
    }
}

@Preview(showBackground = true)
@Composable
private fun SavedScreenPreview() {
    DoljabiTheme {
        SavedScreen(
            onNextPoseClick = {},
            onRetryClick = {},
            onBackClick = {}
        )
    }
}
