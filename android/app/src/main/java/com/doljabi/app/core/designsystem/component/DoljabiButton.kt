package com.doljabi.app.core.designsystem.component

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.core.designsystem.icon.DoljabiIcons
import com.doljabi.app.core.designsystem.theme.DoljabiBorder
import com.doljabi.app.core.designsystem.theme.DoljabiColor
import com.doljabi.app.core.designsystem.theme.DoljabiPadding
import com.doljabi.app.core.designsystem.theme.DoljabiRadius
import com.doljabi.app.core.designsystem.theme.DoljabiSize
import com.doljabi.app.core.designsystem.theme.DoljabiSpacing
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

private val PillShape = RoundedCornerShape(DoljabiRadius.Full)
private val CameraButtonShape = RoundedCornerShape(DoljabiRadius.Lg)
private val ButtonContentPadding = PaddingValues(
    horizontal = DoljabiPadding.ButtonHorizontal,
    vertical = DoljabiPadding.ButtonVertical
)

// 주 버튼. 검정 알약 모양, 높이 56
@Composable
fun DoljabiPrimaryButton(
    text: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    leadingIcon: ImageVector? = null
) {
    Button(
        onClick = onClick,
        modifier = modifier.height(DoljabiSize.Button),
        enabled = enabled,
        shape = PillShape,
        colors = ButtonDefaults.buttonColors(
            containerColor = DoljabiColor.Primary,
            contentColor = DoljabiColor.OnPrimary,
            disabledContainerColor = DoljabiColor.Border,
            disabledContentColor = DoljabiColor.TextSecondary
        ),
        contentPadding = ButtonContentPadding
    ) {
        ButtonContent(text = text, leadingIcon = leadingIcon)
    }
}

// 보조 버튼. 흰 바탕 + 검정 테두리 알약 모양, 높이 56
@Composable
fun DoljabiSecondaryButton(
    text: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    leadingIcon: ImageVector? = null
) {
    OutlinedButton(
        onClick = onClick,
        modifier = modifier.height(DoljabiSize.Button),
        enabled = enabled,
        shape = PillShape,
        colors = ButtonDefaults.outlinedButtonColors(
            containerColor = DoljabiColor.OnPrimary,
            contentColor = DoljabiColor.Primary,
            disabledContentColor = DoljabiColor.TextSecondary
        ),
        border = BorderStroke(
            DoljabiBorder.Thick,
            if (enabled) DoljabiColor.Primary else DoljabiColor.Border
        ),
        contentPadding = ButtonContentPadding
    ) {
        ButtonContent(text = text, leadingIcon = leadingIcon)
    }
}

enum class DoljabiCameraButtonStyle {
    // 흰 바탕 (주 동작)
    Filled,

    // 반투명 흰색 (보조 동작)
    Glass
}

// 카메라 · 영상 위에 올리는 버튼. 모서리 16, 높이 56 (FDB-003 완료 / 다시 오르기)
@Composable
fun DoljabiCameraButton(
    text: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    style: DoljabiCameraButtonStyle = DoljabiCameraButtonStyle.Filled,
    leadingIcon: ImageVector? = null
) {
    val isFilled = style == DoljabiCameraButtonStyle.Filled
    Button(
        onClick = onClick,
        modifier = modifier.height(DoljabiSize.Button),
        shape = CameraButtonShape,
        colors = ButtonDefaults.buttonColors(
            containerColor = if (isFilled) DoljabiColor.OnPrimary else GlassButtonColor,
            contentColor = if (isFilled) DoljabiColor.Primary else DoljabiColor.OnPrimary
        ),
        contentPadding = ButtonContentPadding
    ) {
        ButtonContent(text = text, leadingIcon = leadingIcon)
    }
}

// 카메라 위 반투명 버튼 바탕 (v7 rgba(255,255,255,.16))
private val GlassButtonColor = DoljabiColor.OnPrimary.copy(alpha = 0.16f)

// Button 의 RowScope 안에서만 부른다. 아이콘 · 간격 · 글자를 버튼 줄에 바로 놓는다
@Composable
private fun RowScope.ButtonContent(text: String, leadingIcon: ImageVector?) {
    if (leadingIcon != null) {
        Icon(
            imageVector = leadingIcon,
            contentDescription = null,
            modifier = Modifier.size(DoljabiSize.ButtonIcon)
        )
        Spacer(modifier = Modifier.width(DoljabiSpacing.Sm))
    }
    Text(text = text, style = MaterialTheme.typography.labelLarge)
}

@Preview(showBackground = true, widthDp = 360)
@Composable
private fun ButtonPreview() {
    DoljabiTheme {
        Column(
            modifier = Modifier.padding(DoljabiPadding.Screen),
            verticalArrangement = Arrangement.spacedBy(DoljabiSpacing.Md)
        ) {
            DoljabiPrimaryButton(text = "오르러 가기", onClick = {}, modifier = Modifier.fillMaxWidth())
            DoljabiPrimaryButton(
                text = "오르러 가기",
                onClick = {},
                modifier = Modifier.fillMaxWidth(),
                enabled = false
            )
            DoljabiSecondaryButton(text = "다시 세팅", onClick = {}, modifier = Modifier.fillMaxWidth())
        }
    }
}

@Preview(showBackground = true, backgroundColor = 0xFF1D1D1D, widthDp = 360)
@Composable
private fun CameraButtonPreview() {
    DoljabiTheme {
        Row(
            modifier = Modifier.padding(DoljabiPadding.Screen),
            horizontalArrangement = Arrangement.spacedBy(DoljabiSpacing.Md)
        ) {
            DoljabiCameraButton(
                text = "완료",
                onClick = {},
                modifier = Modifier.weight(1f),
                leadingIcon = DoljabiIcons.Check
            )
            DoljabiCameraButton(
                text = "다시 오르기",
                onClick = {},
                modifier = Modifier.weight(1f),
                style = DoljabiCameraButtonStyle.Glass,
                leadingIcon = DoljabiIcons.Retry
            )
        }
    }
}
