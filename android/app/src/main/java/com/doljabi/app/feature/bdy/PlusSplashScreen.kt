package com.doljabi.app.feature.bdy

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.core.designsystem.component.PlaceholderScreen
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// BDY-002 PLUS 스플래시. 자리 표시 화면 (S15P31A203-111), 범위 미정
@Composable
fun PlusSplashScreen(onBackClick: () -> Unit, modifier: Modifier = Modifier) {
    PlaceholderScreen(
        screenId = "BDY-002",
        title = "PLUS 스플래시 (정밀 분석은 2차)",
        modifier = modifier,
        onBackClick = onBackClick
    )
}

@Preview(showBackground = true)
@Composable
private fun PlusSplashScreenPreview() {
    DoljabiTheme {
        PlusSplashScreen(
            onBackClick = {}
        )
    }
}
