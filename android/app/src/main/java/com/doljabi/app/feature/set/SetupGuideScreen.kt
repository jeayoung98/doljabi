package com.doljabi.app.feature.set

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.core.designsystem.component.PlaceholderAction
import com.doljabi.app.core.designsystem.component.PlaceholderScreen
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// SET-001 거치 가이드. 자리 표시 화면 (S15P31A203-111), 실제 화면은 S15P31A203-129 에서 만든다
@Composable
fun SetupGuideScreen(
    onDoneClick: () -> Unit,
    onBackClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    PlaceholderScreen(
        screenId = "SET-001",
        title = "거치 가이드",
        modifier = modifier,
        onBackClick = onBackClick
    ) {
        PlaceholderAction(text = "(데모) 촬영 완료 → 다음", onClick = onDoneClick)
    }
}

@Preview(showBackground = true)
@Composable
private fun SetupGuideScreenPreview() {
    DoljabiTheme {
        SetupGuideScreen(
            onDoneClick = {},
            onBackClick = {}
        )
    }
}
