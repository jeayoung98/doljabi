package com.doljabi.app.feature.lgn

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.core.designsystem.component.PlaceholderAction
import com.doljabi.app.core.designsystem.component.PlaceholderScreen
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// LGN-001 구글 로그인. 자리 표시 화면 (S15P31A203-111), 실제 화면은 S15P31A203-116 에서 만든다
@Composable
fun LoginScreen(
    onNewUserClick: () -> Unit,
    onExistingUserClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    PlaceholderScreen(
        screenId = "LGN-001",
        title = "구글 로그인",
        modifier = modifier,
        showWordmark = true
    ) {
        PlaceholderAction(text = "신규 회원 → 기본 정보", onClick = onNewUserClick)
        PlaceholderAction(text = "기존 회원 → 홈", onClick = onExistingUserClick)
    }
}

@Preview(showBackground = true)
@Composable
private fun LoginScreenPreview() {
    DoljabiTheme {
        LoginScreen(
            onNewUserClick = {},
            onExistingUserClick = {}
        )
    }
}
