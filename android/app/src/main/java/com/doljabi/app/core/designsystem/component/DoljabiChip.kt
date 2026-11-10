package com.doljabi.app.core.designsystem.component

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.core.designsystem.theme.DoljabiColor
import com.doljabi.app.core.designsystem.theme.DoljabiElevation
import com.doljabi.app.core.designsystem.theme.DoljabiPadding
import com.doljabi.app.core.designsystem.theme.DoljabiRadius
import com.doljabi.app.core.designsystem.theme.DoljabiSize
import com.doljabi.app.core.designsystem.theme.DoljabiSpacing
import com.doljabi.app.core.designsystem.theme.DoljabiTheme
import com.doljabi.app.core.designsystem.theme.StoneColor

// 상단 칩. 날짜 · 암장 이름, 상태(점 + 글자) 표시. 누르는 기능은 없다
@Composable
fun DoljabiChip(text: String, modifier: Modifier = Modifier, dotColor: Color? = null) {
    Surface(
        modifier = modifier.height(DoljabiSize.Chip),
        shape = RoundedCornerShape(DoljabiRadius.Full),
        color = DoljabiColor.OnPrimary,
        contentColor = DoljabiColor.TextSecondary,
        shadowElevation = DoljabiElevation.Sm
    ) {
        Row(
            modifier = Modifier.padding(horizontal = DoljabiSpacing.Md),
            horizontalArrangement = Arrangement.spacedBy(DoljabiSpacing.Sm),
            verticalAlignment = Alignment.CenterVertically
        ) {
            if (dotColor != null) {
                Box(
                    modifier = Modifier
                        .size(DoljabiSize.ChipDot)
                        .background(dotColor, CircleShape)
                )
            }
            Text(text = text, style = MaterialTheme.typography.labelMedium)
        }
    }
}

@Preview(showBackground = true, backgroundColor = 0xFFF5F5F4)
@Composable
private fun ChipPreview() {
    DoljabiTheme {
        Column(
            modifier = Modifier.padding(DoljabiPadding.Screen),
            verticalArrangement = Arrangement.spacedBy(DoljabiSpacing.Md)
        ) {
            DoljabiChip(text = "Oct. 22 · 더클라임 강남")
            DoljabiChip(text = "수평 맞음", dotColor = StoneColor.Green)
        }
    }
}
