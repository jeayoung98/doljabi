package com.doljabi.app.feature.arc

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.core.designsystem.component.PlaceholderAction
import com.doljabi.app.core.designsystem.component.PlaceholderScreen
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// ARC-001 아카이브. 자리 표시 화면 (S15P31A203-111), 실제 화면은 S15P31A203-144 에서 만든다
@Composable
fun ArchiveScreen(
    onProblemClick: () -> Unit,
    onMyClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    PlaceholderScreen(
        screenId = "ARC-001",
        title = "아카이브",
        modifier = modifier,
        showWordmark = true,
        onMyClick = onMyClick
    ) {
        PlaceholderAction(text = "문제 카드 → 문제 상세", onClick = onProblemClick)
    }
}

@Preview(showBackground = true)
@Composable
private fun ArchiveScreenPreview() {
    DoljabiTheme {
        ArchiveScreen(
            onProblemClick = {},
            onMyClick = {}
        )
    }
}
