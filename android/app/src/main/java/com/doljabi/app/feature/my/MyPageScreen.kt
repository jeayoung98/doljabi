package com.doljabi.app.feature.my

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.core.designsystem.component.PlaceholderAction
import com.doljabi.app.core.designsystem.component.PlaceholderScreen
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// MY-001 마이페이지. 자리 표시 화면 (S15P31A203-111), 실제 화면은 S15P31A203-117 에서 만든다
@Composable
fun MyPageScreen(
    onLogoutClick: () -> Unit,
    onBackClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    PlaceholderScreen(
        screenId = "MY-001",
        title = "마이페이지",
        modifier = modifier,
        onBackClick = onBackClick
    ) {
        PlaceholderAction(text = "로그아웃 → 로그인", onClick = onLogoutClick)
    }
}

@Preview(showBackground = true)
@Composable
private fun MyPageScreenPreview() {
    DoljabiTheme {
        MyPageScreen(
            onLogoutClick = {},
            onBackClick = {}
        )
    }
}
