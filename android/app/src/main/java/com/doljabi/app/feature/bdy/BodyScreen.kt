package com.doljabi.app.feature.bdy

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.core.designsystem.component.PlaceholderAction
import com.doljabi.app.core.designsystem.component.PlaceholderScreen
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// BDY-001 신체 정보. 자리 표시 화면 (S15P31A203-111), 실제 화면은 S15P31A203-126 에서 만든다
@Composable
fun BodyScreen(onPlusClick: () -> Unit, onMyClick: () -> Unit, modifier: Modifier = Modifier) {
    PlaceholderScreen(
        screenId = "BDY-001",
        title = "신체 정보",
        modifier = modifier,
        showWordmark = true,
        onMyClick = onMyClick
    ) {
        PlaceholderAction(text = "정밀 분석 PLUS", onClick = onPlusClick)
    }
}

@Preview(showBackground = true)
@Composable
private fun BodyScreenPreview() {
    DoljabiTheme {
        BodyScreen(
            onPlusClick = {},
            onMyClick = {}
        )
    }
}
