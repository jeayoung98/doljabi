package com.doljabi.app.feature.clm

import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.core.designsystem.component.PlaceholderAction
import com.doljabi.app.core.designsystem.component.PlaceholderScreen
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// CLM-001 녹화 대기 · CLM-001B 등반 중. 자리 표시 화면 (S15P31A203-111), 실제 화면은 S15P31A203-137 에서 만든다
// 대기와 등반 중은 같은 라우트의 상태다. 취소는 화면을 옮기지 않고 저장 없이 대기 상태로 돌아간다
@Composable
fun RecordScreen(
    onStopClick: () -> Unit,
    onTopDetect: () -> Unit,
    onCameraMove: () -> Unit,
    onBackClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    var isRecording by rememberSaveable { mutableStateOf(false) }
    PlaceholderScreen(
        screenId = if (isRecording) "CLM-001B" else "CLM-001",
        title = if (isRecording) "등반 중 · 녹화" else "녹화 대기",
        modifier = modifier,
        onBackClick = onBackClick
    ) {
        if (isRecording) {
            PlaceholderAction(text = "녹화 종료 → 자동 저장", onClick = onStopClick)
            PlaceholderAction(text = "취소 → 저장 없이 녹화 대기", onClick = { isRecording = false })
            PlaceholderAction(text = "(데모) 완등 자동 감지", onClick = onTopDetect)
            PlaceholderAction(text = "(데모) 카메라 이동 → 다시 세팅", onClick = onCameraMove)
        } else {
            PlaceholderAction(text = "녹화 시작", onClick = { isRecording = true })
        }
    }
}

@Preview(showBackground = true)
@Composable
private fun RecordScreenPreview() {
    DoljabiTheme {
        RecordScreen(
            onStopClick = {},
            onTopDetect = {},
            onCameraMove = {},
            onBackClick = {}
        )
    }
}
