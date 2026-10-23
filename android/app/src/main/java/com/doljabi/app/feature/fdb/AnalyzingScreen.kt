package com.doljabi.app.feature.fdb

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.core.designsystem.component.PlaceholderAction
import com.doljabi.app.core.designsystem.component.PlaceholderScreen
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// FDB-002 다음 자세 분석 대기. 자리 표시 화면 (S15P31A203-111), 실제 화면은 S15P31A203-138 에서 만든다
@Composable
fun AnalyzingScreen(
    onAnalysisComplete: () -> Unit,
    onRetryClick: () -> Unit,
    onBackClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    PlaceholderScreen(
        screenId = "FDB-002 · 002X",
        title = "다음 자세 분석 대기",
        modifier = modifier,
        onBackClick = onBackClick
    ) {
        PlaceholderAction(text = "(데모) 분석 완료 → 결과", onClick = onAnalysisComplete)
        PlaceholderAction(text = "(FDB-002X 실패) 다시 오르기 → 녹화 대기", onClick = onRetryClick)
    }
}

@Preview(showBackground = true)
@Composable
private fun AnalyzingScreenPreview() {
    DoljabiTheme {
        AnalyzingScreen(
            onAnalysisComplete = {},
            onRetryClick = {},
            onBackClick = {}
        )
    }
}
