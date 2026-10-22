package com.doljabi.app.core.designsystem.component

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.core.designsystem.theme.DoljabiColor
import com.doljabi.app.core.designsystem.theme.DoljabiPadding
import com.doljabi.app.core.designsystem.theme.DoljabiSpacing
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// 화면 작업 전 자리 표시용 화면 (S15P31A203-111). 화면 ID 와 이름, 다음 화면으로 가는 버튼만 보인다
// 모든 화면이 실제 UI 로 바뀌면 이 파일을 지운다. 그래서 문구는 strings.xml 에 넣지 않았다
@Composable
fun PlaceholderScreen(
    screenId: String,
    title: String,
    modifier: Modifier = Modifier,
    showWordmark: Boolean = false,
    onBackClick: (() -> Unit)? = null,
    onMyClick: (() -> Unit)? = null,
    content: @Composable ColumnScope.() -> Unit = {}
) {
    Column(
        modifier = modifier
            .fillMaxSize()
            .background(DoljabiColor.Background)
            .systemBarsPadding()
    ) {
        DoljabiTopBar(
            showWordmark = showWordmark,
            onBackClick = onBackClick,
            onMyClick = onMyClick
        )
        Column(
            modifier = Modifier.padding(horizontal = DoljabiPadding.Screen),
            verticalArrangement = Arrangement.spacedBy(DoljabiSpacing.Md)
        ) {
            Text(
                text = screenId,
                style = MaterialTheme.typography.labelMedium,
                color = DoljabiColor.TextSecondary
            )
            Text(text = title, style = MaterialTheme.typography.headlineSmall)
            content()
        }
    }
}

// 자리 표시 화면의 이동 버튼
@Composable
fun PlaceholderAction(text: String, onClick: () -> Unit, modifier: Modifier = Modifier) {
    DoljabiSecondaryButton(
        text = text,
        onClick = onClick,
        modifier = modifier.fillMaxWidth()
    )
}

@Preview(showBackground = true)
@Composable
private fun PlaceholderScreenPreview() {
    DoljabiTheme {
        PlaceholderScreen(screenId = "PRB-001", title = "문제 페이지", onBackClick = {}) {
            PlaceholderAction(text = "오르기 → 녹화 대기", onClick = {})
        }
    }
}
