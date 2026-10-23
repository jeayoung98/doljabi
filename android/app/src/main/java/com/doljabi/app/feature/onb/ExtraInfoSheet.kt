package com.doljabi.app.feature.onb

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.R
import com.doljabi.app.core.designsystem.component.DoljabiPrimaryButton
import com.doljabi.app.core.designsystem.component.DoljabiSecondaryButton
import com.doljabi.app.core.designsystem.theme.DoljabiBorder
import com.doljabi.app.core.designsystem.theme.DoljabiColor
import com.doljabi.app.core.designsystem.theme.DoljabiRadius
import com.doljabi.app.core.designsystem.theme.DoljabiSpacing
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// ONB-001-(001) 추가 정보 권유 시트. 지금 입력 → BDY-003 정밀 분석 (2차라 지금은 자리 표시 화면)
@Composable
fun ExtraInfoSheetContent(
    onLaterClick: () -> Unit,
    onNowClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    Column(modifier = modifier) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(
                text = stringResource(R.string.onb_extra_title),
                style = MaterialTheme.typography.headlineSmall
            )
            Surface(
                modifier = Modifier.padding(start = DoljabiSpacing.Sm),
                shape = RoundedCornerShape(DoljabiRadius.Full),
                border = BorderStroke(DoljabiBorder.Thin, DoljabiColor.Primary),
                color = DoljabiColor.OnPrimary
            ) {
                Text(
                    text = stringResource(R.string.onb_extra_plus),
                    modifier = Modifier.padding(
                        horizontal = DoljabiSpacing.Sm,
                        vertical = DoljabiSpacing.Xxs
                    ),
                    style = MaterialTheme.typography.labelSmall
                )
            }
        }
        Text(
            text = stringResource(R.string.onb_extra_desc),
            modifier = Modifier.padding(top = DoljabiSpacing.Sm),
            style = MaterialTheme.typography.bodyMedium,
            color = DoljabiColor.TextSecondary
        )
        Row(
            modifier = Modifier.padding(top = DoljabiSpacing.Xxl),
            horizontalArrangement = Arrangement.spacedBy(DoljabiSpacing.Md)
        ) {
            DoljabiSecondaryButton(
                text = stringResource(R.string.onb_extra_later),
                onClick = onLaterClick,
                modifier = Modifier.weight(1f)
            )
            DoljabiPrimaryButton(
                text = stringResource(R.string.onb_extra_now),
                onClick = onNowClick,
                modifier = Modifier.weight(1f)
            )
        }
    }
}

@Preview(showBackground = true, widthDp = 360)
@Composable
private fun ExtraInfoSheetContentPreview() {
    DoljabiTheme {
        ExtraInfoSheetContent(
            onLaterClick = {},
            onNowClick = {},
            modifier = Modifier.padding(DoljabiSpacing.Xl)
        )
    }
}
