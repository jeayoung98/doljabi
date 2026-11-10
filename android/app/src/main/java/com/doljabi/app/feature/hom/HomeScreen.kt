package com.doljabi.app.feature.hom

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.core.designsystem.component.PlaceholderAction
import com.doljabi.app.core.designsystem.component.PlaceholderScreen
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// HOM-001 홈. 자리 표시 화면 (S15P31A203-111), 실제 화면은 S15P31A203-87 에서 만든다
@Composable
fun HomeScreen(onProblemClick: () -> Unit, onMyClick: () -> Unit, modifier: Modifier = Modifier) {
    PlaceholderScreen(
        screenId = "HOM-001",
        title = "홈",
        modifier = modifier,
        showWordmark = true,
        onMyClick = onMyClick
    ) {
        PlaceholderAction(text = "문제 돌 → 문제 페이지", onClick = onProblemClick)
    }
}

@Preview(showBackground = true)
@Composable
private fun HomeScreenPreview() {
    DoljabiTheme {
        HomeScreen(
            onProblemClick = {},
            onMyClick = {}
        )
    }
}
