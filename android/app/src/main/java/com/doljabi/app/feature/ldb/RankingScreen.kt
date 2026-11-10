package com.doljabi.app.feature.ldb

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.core.designsystem.component.PlaceholderScreen
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// LDB-001 랭킹. 자리 표시 화면 (S15P31A203-111), 범위 2차
@Composable
fun RankingScreen(onMyClick: () -> Unit, modifier: Modifier = Modifier) {
    PlaceholderScreen(
        screenId = "LDB-001",
        title = "랭킹 (2차 · 준비 중)",
        modifier = modifier,
        showWordmark = true,
        onMyClick = onMyClick
    )
}

@Preview(showBackground = true)
@Composable
private fun RankingScreenPreview() {
    DoljabiTheme {
        RankingScreen(
            onMyClick = {}
        )
    }
}
