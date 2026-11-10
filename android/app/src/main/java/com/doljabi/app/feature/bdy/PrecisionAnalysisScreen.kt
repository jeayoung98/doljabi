package com.doljabi.app.feature.bdy

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.core.designsystem.component.PlaceholderScreen
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// BDY-003 정밀 분석. 자리 표시 화면 (S15P31A203-120), 범위 2차
// 추가 정보 권유 시트(ONB-001-(001))의 지금 입력 · BDY-002 PLUS 에서 들어온다
@Composable
fun PrecisionAnalysisScreen(onBackClick: () -> Unit, modifier: Modifier = Modifier) {
    PlaceholderScreen(
        screenId = "BDY-003",
        title = "정밀 분석 (2차 · 준비 중)",
        modifier = modifier,
        onBackClick = onBackClick
    )
}

@Preview(showBackground = true)
@Composable
private fun PrecisionAnalysisScreenPreview() {
    DoljabiTheme {
        PrecisionAnalysisScreen(onBackClick = {})
    }
}
