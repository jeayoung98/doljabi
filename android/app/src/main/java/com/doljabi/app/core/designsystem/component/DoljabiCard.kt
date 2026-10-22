package com.doljabi.app.core.designsystem.component

import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.core.designsystem.theme.DoljabiColor
import com.doljabi.app.core.designsystem.theme.DoljabiElevation
import com.doljabi.app.core.designsystem.theme.DoljabiPadding
import com.doljabi.app.core.designsystem.theme.DoljabiRadius
import com.doljabi.app.core.designsystem.theme.DoljabiSpacing
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

private val CardShape = RoundedCornerShape(DoljabiRadius.Xl)

// 흰 카드. 모서리 24, 그림자 Lg. onClick 이 있으면 눌리는 카드가 된다
@Composable
fun DoljabiCard(
    modifier: Modifier = Modifier,
    onClick: (() -> Unit)? = null,
    content: @Composable ColumnScope.() -> Unit
) {
    if (onClick != null) {
        Surface(
            onClick = onClick,
            modifier = modifier,
            shape = CardShape,
            color = DoljabiColor.OnPrimary,
            contentColor = DoljabiColor.TextPrimary,
            shadowElevation = DoljabiElevation.Lg
        ) {
            Column(modifier = Modifier.padding(DoljabiPadding.Card), content = content)
        }
    } else {
        Surface(
            modifier = modifier,
            shape = CardShape,
            color = DoljabiColor.OnPrimary,
            contentColor = DoljabiColor.TextPrimary,
            shadowElevation = DoljabiElevation.Lg
        ) {
            Column(modifier = Modifier.padding(DoljabiPadding.Card), content = content)
        }
    }
}

@Preview(showBackground = true, backgroundColor = 0xFFF5F5F4, widthDp = 360)
@Composable
private fun CardPreview() {
    DoljabiTheme {
        DoljabiCard(
            modifier = Modifier
                .padding(DoljabiPadding.Screen)
                .fillMaxWidth(),
            onClick = {}
        ) {
            Text(text = "키", style = MaterialTheme.typography.bodySmall)
            Text(
                text = "172.0cm",
                modifier = Modifier.padding(top = DoljabiSpacing.Xs),
                style = MaterialTheme.typography.headlineSmall
            )
        }
    }
}
