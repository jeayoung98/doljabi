package com.doljabi.app.feature.fdb

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.core.designsystem.component.PlaceholderAction
import com.doljabi.app.core.designsystem.component.PlaceholderScreen
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// FDB-001S 완등 · 자동 저장. 자리 표시 화면 (S15P31A203-111), 실제 화면은 S15P31A203-142 에서 만든다
@Composable
fun TopDetectedScreen(
    onCameraStill: () -> Unit,
    onCameraShake: () -> Unit,
    modifier: Modifier = Modifier
) {
    PlaceholderScreen(
        screenId = "FDB-001S",
        title = "완등 · 자동 저장",
        modifier = modifier
    ) {
        PlaceholderAction(text = "(데모) 카메라 그대로 → 녹화 대기", onClick = onCameraStill)
        PlaceholderAction(text = "(데모) 카메라 흔들림 → 거치 가이드", onClick = onCameraShake)
    }
}

@Preview(showBackground = true)
@Composable
private fun TopDetectedScreenPreview() {
    DoljabiTheme {
        TopDetectedScreen(
            onCameraStill = {},
            onCameraShake = {}
        )
    }
}
