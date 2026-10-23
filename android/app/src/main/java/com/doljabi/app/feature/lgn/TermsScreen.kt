package com.doljabi.app.feature.lgn

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.core.designsystem.component.DoljabiTopBar
import com.doljabi.app.core.designsystem.theme.DoljabiColor
import com.doljabi.app.core.designsystem.theme.DoljabiPadding
import com.doljabi.app.core.designsystem.theme.DoljabiSpacing
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// 약관 상세. 약관 · 동의 시트의 > 를 누르면 열린다 (마이페이지에서도 쓸 예정)
@Composable
fun TermsScreen(type: TermsType, onBackClick: () -> Unit, modifier: Modifier = Modifier) {
    val context = LocalContext.current
    val body = remember(type) {
        // Windows 에서 받은 파일은 줄바꿈이 CRLF 일 수 있어서 LF 로 맞춘다
        context.resources.openRawResource(type.bodyRes)
            .bufferedReader()
            .use { it.readText() }
            .replace("\r\n", "\n")
    }
    TermsContent(
        title = stringResource(type.titleRes),
        body = body,
        onBackClick = onBackClick,
        modifier = modifier
    )
}

@Composable
private fun TermsContent(
    title: String,
    body: String,
    onBackClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier
            .fillMaxSize()
            .background(DoljabiColor.Background)
            .systemBarsPadding()
    ) {
        DoljabiTopBar(title = title, onBackClick = onBackClick)
        Text(
            text = body,
            modifier = Modifier
                .verticalScroll(rememberScrollState())
                .padding(horizontal = DoljabiPadding.Screen)
                .padding(bottom = DoljabiSpacing.Xxxl),
            style = MaterialTheme.typography.bodyMedium,
            color = DoljabiColor.TextPrimary
        )
    }
}

@Preview(showBackground = true)
@Composable
private fun TermsContentPreview() {
    DoljabiTheme {
        TermsContent(
            title = "서비스 이용약관",
            body = "제1조 (목적)\n이 약관은 돌잡이 서비스 이용에 필요한 사항을 정합니다.",
            onBackClick = {}
        )
    }
}
