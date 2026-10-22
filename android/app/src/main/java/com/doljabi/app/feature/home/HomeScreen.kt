package com.doljabi.app.feature.home

import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.R
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// 자리 표시용 화면. 홈 화면 UI(S15P31A203-87)와 화면 이동(S15P31A203-111)에서 바뀐다
@Composable
fun HomeScreen(modifier: Modifier = Modifier) {
    Text(
        text = stringResource(R.string.app_name),
        modifier = modifier
    )
}

@Preview(showBackground = true)
@Composable
private fun HomeScreenPreview() {
    DoljabiTheme {
        HomeScreen()
    }
}
