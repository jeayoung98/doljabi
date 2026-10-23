package com.doljabi.app.feature.lgn

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.graphics.vector.addPathNodes
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.doljabi.app.R
import com.doljabi.app.core.designsystem.theme.DoljabiBorder
import com.doljabi.app.core.designsystem.theme.DoljabiRadius
import com.doljabi.app.core.designsystem.theme.DoljabiSize
import com.doljabi.app.core.designsystem.theme.DoljabiSpacing

// Google 로그인 버튼. 색과 G 로고는 Google 로그인 브랜드 규칙(흰 바탕 버튼)을 따르므로 토큰 대신 이 값을 쓴다
private val GoogleButtonBorder = Color(0xFF747775)
private val GoogleButtonText = Color(0xFF1F1F1F)

@Composable
fun GoogleSignInButton(
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    isLoading: Boolean = false
) {
    OutlinedButton(
        onClick = onClick,
        modifier = modifier.height(DoljabiSize.Button),
        enabled = !isLoading,
        shape = RoundedCornerShape(DoljabiRadius.Full),
        border = BorderStroke(DoljabiBorder.Thin, GoogleButtonBorder),
        colors = ButtonDefaults.outlinedButtonColors(
            containerColor = Color.White,
            contentColor = GoogleButtonText,
            disabledContainerColor = Color.White,
            disabledContentColor = GoogleButtonText
        )
    ) {
        if (isLoading) {
            CircularProgressIndicator(
                modifier = Modifier.size(DoljabiSize.ButtonIcon),
                color = GoogleButtonText,
                strokeWidth = DoljabiBorder.Thick
            )
        } else {
            Icon(
                imageVector = GoogleLogo,
                contentDescription = null,
                modifier = Modifier.size(DoljabiSize.ButtonIcon),
                tint = Color.Unspecified
            )
        }
        Spacer(modifier = Modifier.width(DoljabiSpacing.Md))
        Text(
            text = stringResource(R.string.lgn_google_continue),
            style = MaterialTheme.typography.bodyLarge,
            fontWeight = FontWeight.Medium
        )
    }
}

// Google "G" 로고 (48 x 48 기준)
private val GoogleLogo: ImageVector = ImageVector.Builder(
    name = "GoogleLogo",
    defaultWidth = 20.dp,
    defaultHeight = 20.dp,
    viewportWidth = 48f,
    viewportHeight = 48f
).apply {
    addPath(
        pathData = addPathNodes(
            "M24 9.5c3.54 0 6.71 1.22 9.21 3.6l6.85-6.85C35.9 2.38 30.47 0 24 0 " +
                "14.62 0 6.51 5.38 2.56 13.22l7.98 6.19C12.43 13.72 17.74 9.5 24 9.5z"
        ),
        fill = SolidColor(Color(0xFFEA4335))
    )
    addPath(
        pathData = addPathNodes(
            "M46.98 24.55c0-1.57-.15-3.09-.38-4.55H24v9.02h12.94c-.58 2.96-2.26 " +
                "5.48-4.78 7.18l7.73 6c4.51-4.18 7.09-10.36 7.09-17.65z"
        ),
        fill = SolidColor(Color(0xFF4285F4))
    )
    addPath(
        pathData = addPathNodes(
            "M10.53 28.59c-.48-1.45-.76-2.99-.76-4.59s.27-3.14.76-4.59l-7.98-6.19" +
                "C.92 16.46 0 20.12 0 24c0 3.88.92 7.54 2.56 10.78l7.97-6.19z"
        ),
        fill = SolidColor(Color(0xFFFBBC05))
    )
    addPath(
        pathData = addPathNodes(
            "M24 48c6.48 0 11.93-2.13 15.89-5.81l-7.73-6c-2.15 1.45-4.92 2.3-8.16 " +
                "2.3-6.26 0-11.57-4.22-13.47-9.91l-7.98 6.19C6.51 42.62 14.62 48 24 48z"
        ),
        fill = SolidColor(Color(0xFF34A853))
    )
}.build()
