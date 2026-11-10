package com.doljabi.app.core.designsystem.component

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.Icon
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.core.designsystem.icon.DoljabiIcons
import com.doljabi.app.core.designsystem.theme.DoljabiBorder
import com.doljabi.app.core.designsystem.theme.DoljabiColor
import com.doljabi.app.core.designsystem.theme.DoljabiPadding
import com.doljabi.app.core.designsystem.theme.DoljabiSize
import com.doljabi.app.core.designsystem.theme.DoljabiSpacing
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// 체크 원. 선택하면 검정 원 + 흰 체크, 아니면 회색 테두리 원 (약관 동의, 잘 모르겠어요)
// 누르는 처리는 쓰는 쪽 줄(Row) 전체에 둔다
@Composable
fun DoljabiCheckCircle(checked: Boolean, modifier: Modifier = Modifier) {
    val base = modifier.size(DoljabiSize.CheckCircle)
    Box(
        modifier = if (checked) {
            base.background(DoljabiColor.Primary, CircleShape)
        } else {
            base.border(DoljabiBorder.Thick, DoljabiColor.Border, CircleShape)
        },
        contentAlignment = Alignment.Center
    ) {
        if (checked) {
            Icon(
                imageVector = DoljabiIcons.Check,
                contentDescription = null,
                modifier = Modifier.size(DoljabiSize.CheckIcon),
                tint = DoljabiColor.OnPrimary
            )
        }
    }
}

@Preview(showBackground = true)
@Composable
private fun CheckCirclePreview() {
    DoljabiTheme {
        Row(
            modifier = Modifier.padding(DoljabiPadding.Screen),
            horizontalArrangement = Arrangement.spacedBy(DoljabiSpacing.Md)
        ) {
            DoljabiCheckCircle(checked = true)
            DoljabiCheckCircle(checked = false)
        }
    }
}
