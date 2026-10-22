package com.doljabi.app.core.designsystem.component

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.R
import com.doljabi.app.core.designsystem.icon.DoljabiIcons
import com.doljabi.app.core.designsystem.theme.DoljabiBorder
import com.doljabi.app.core.designsystem.theme.DoljabiColor
import com.doljabi.app.core.designsystem.theme.DoljabiElevation
import com.doljabi.app.core.designsystem.theme.DoljabiPadding
import com.doljabi.app.core.designsystem.theme.DoljabiSize
import com.doljabi.app.core.designsystem.theme.DoljabiSpacing
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// 뒤로 버튼(왼쪽 4dp)과 상관없이 워드마크는 화면 좌우 여백 20 에 맞춘다
private val WordmarkStartPadding = DoljabiPadding.Screen - DoljabiSpacing.Xs

// 상단 바. 높이 60
// 왼쪽: onBackClick 이 있으면 뒤로 버튼, 없고 showWordmark 면 DOLJABI 워드마크
// 가운데: title (있을 때만)
// 오른쪽: onMyClick 이 있으면 MY 원형 버튼
// 카메라 · 영상 위에서는 contentColor 를 DoljabiColor.OnPrimary 로 준다
@Composable
fun DoljabiTopBar(
    modifier: Modifier = Modifier,
    title: String? = null,
    onBackClick: (() -> Unit)? = null,
    showWordmark: Boolean = false,
    onMyClick: (() -> Unit)? = null,
    contentColor: Color = DoljabiColor.TextPrimary
) {
    CompositionLocalProvider(LocalContentColor provides contentColor) {
        Box(
            modifier = modifier
                .fillMaxWidth()
                .height(DoljabiSize.TopBar)
                .padding(start = DoljabiSpacing.Xs, end = DoljabiSpacing.Lg)
        ) {
            Row(
                modifier = Modifier.align(Alignment.CenterStart),
                verticalAlignment = Alignment.CenterVertically
            ) {
                when {
                    onBackClick != null -> IconButton(
                        onClick = onBackClick,
                        modifier = Modifier.size(DoljabiSize.IconButton)
                    ) {
                        Icon(
                            imageVector = DoljabiIcons.Back,
                            contentDescription = stringResource(R.string.common_back)
                        )
                    }

                    showWordmark -> Text(
                        text = stringResource(R.string.common_wordmark),
                        modifier = Modifier.padding(start = WordmarkStartPadding),
                        style = MaterialTheme.typography.titleLarge,
                        fontWeight = FontWeight.Black
                    )
                }
            }
            if (title != null) {
                Text(
                    text = title,
                    modifier = Modifier.align(Alignment.Center),
                    style = MaterialTheme.typography.titleSmall
                )
            }
            if (onMyClick != null) {
                MyButton(onClick = onMyClick, modifier = Modifier.align(Alignment.CenterEnd))
            }
        }
    }
}

// MY 원형 버튼. 프로필 사진은 쓰지 않아서 회색 원으로 둔다
@Composable
private fun MyButton(onClick: () -> Unit, modifier: Modifier = Modifier) {
    val description = stringResource(R.string.common_my)
    Surface(
        onClick = onClick,
        modifier = modifier.size(DoljabiSize.IconButton),
        shape = CircleShape,
        color = DoljabiColor.Border,
        border = BorderStroke(DoljabiBorder.Thick, DoljabiColor.OnPrimary),
        shadowElevation = DoljabiElevation.Sm
    ) {
        Box(contentAlignment = Alignment.Center) {
            Text(
                text = description,
                style = MaterialTheme.typography.labelSmall,
                color = DoljabiColor.OnPrimary
            )
        }
    }
}

@Preview(showBackground = true, widthDp = 360)
@Composable
private fun TopBarPreview() {
    DoljabiTheme {
        Column(verticalArrangement = Arrangement.spacedBy(DoljabiSpacing.Sm)) {
            DoljabiTopBar(showWordmark = true, onMyClick = {})
            DoljabiTopBar(title = "기본 정보", onBackClick = {})
        }
    }
}

@Preview(showBackground = true, backgroundColor = 0xFF1D1D1D, widthDp = 360)
@Composable
private fun TopBarOnCameraPreview() {
    DoljabiTheme {
        DoljabiTopBar(onBackClick = {}, contentColor = DoljabiColor.OnPrimary)
    }
}
