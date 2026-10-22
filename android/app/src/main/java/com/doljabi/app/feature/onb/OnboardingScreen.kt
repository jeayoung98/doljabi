package com.doljabi.app.feature.onb

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.core.designsystem.component.PlaceholderAction
import com.doljabi.app.core.designsystem.component.PlaceholderScreen
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// ONB-001 기본 정보. 자리 표시 화면 (S15P31A203-111), 실제 화면은 S15P31A203-120 에서 만든다
@Composable
fun OnboardingScreen(onDoneClick: () -> Unit, modifier: Modifier = Modifier) {
    PlaceholderScreen(
        screenId = "ONB-001",
        title = "기본 정보",
        modifier = modifier,
        showWordmark = true
    ) {
        PlaceholderAction(text = "오르러 가기 → 홈", onClick = onDoneClick)
    }
}

@Preview(showBackground = true)
@Composable
private fun OnboardingScreenPreview() {
    DoljabiTheme {
        OnboardingScreen(
            onDoneClick = {}
        )
    }
}
