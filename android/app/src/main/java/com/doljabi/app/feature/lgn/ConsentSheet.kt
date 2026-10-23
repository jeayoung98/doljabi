package com.doljabi.app.feature.lgn

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.R
import com.doljabi.app.core.designsystem.component.DoljabiCheckCircle
import com.doljabi.app.core.designsystem.component.DoljabiPrimaryButton
import com.doljabi.app.core.designsystem.icon.DoljabiIcons
import com.doljabi.app.core.designsystem.theme.DoljabiBorder
import com.doljabi.app.core.designsystem.theme.DoljabiColor
import com.doljabi.app.core.designsystem.theme.DoljabiSize
import com.doljabi.app.core.designsystem.theme.DoljabiSpacing
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// LGN-001-(002) 약관 · 동의 시트 "시작 전에" 의 내용. 시트 틀(DoljabiBottomSheet)은 LoginScreen 에서 씌운다
@Composable
fun ConsentSheetContent(
    state: ConsentSheetState,
    onToggle: (TermsType) -> Unit,
    onToggleAll: () -> Unit,
    onTermsClick: (TermsType) -> Unit,
    onAgreeClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    Column(modifier = modifier) {
        Text(
            text = stringResource(R.string.lgn_consent_title),
            style = MaterialTheme.typography.headlineSmall
        )
        ConsentRow(
            text = stringResource(R.string.lgn_consent_all),
            checked = state.allAgreed,
            onClick = onToggleAll,
            modifier = Modifier.padding(top = DoljabiSpacing.Lg),
            bold = true
        )
        HorizontalDivider(
            modifier = Modifier.padding(vertical = DoljabiSpacing.Xs),
            thickness = DoljabiBorder.Thin,
            color = DoljabiColor.Border
        )
        TermsType.entries.forEach { type ->
            ConsentRow(
                text = stringResource(type.titleRes),
                checked = state.isChecked(type),
                onClick = { onToggle(type) },
                tag = stringResource(
                    if (type.required) {
                        R.string.lgn_consent_required
                    } else {
                        R.string.lgn_consent_optional
                    }
                ),
                onDetailClick = { onTermsClick(type) }
            )
        }
        Text(
            text = stringResource(R.string.lgn_permission_title),
            modifier = Modifier.padding(top = DoljabiSpacing.Lg, bottom = DoljabiSpacing.Xs),
            style = MaterialTheme.typography.labelMedium,
            color = DoljabiColor.TextSecondary
        )
        PermissionRow(
            name = stringResource(R.string.lgn_permission_camera),
            description = stringResource(R.string.lgn_permission_camera_desc)
        )
        PermissionRow(
            name = stringResource(R.string.lgn_permission_location),
            description = stringResource(R.string.lgn_permission_location_desc)
        )
        if (state.hasError) {
            Text(
                text = stringResource(R.string.lgn_consent_error),
                modifier = Modifier.padding(top = DoljabiSpacing.Md),
                style = MaterialTheme.typography.bodyMedium,
                color = DoljabiColor.Error
            )
        }
        DoljabiPrimaryButton(
            text = stringResource(R.string.lgn_consent_agree),
            onClick = onAgreeClick,
            modifier = Modifier
                .fillMaxWidth()
                .padding(top = DoljabiSpacing.Xxl),
            enabled = state.agreement.requiredAgreed && !state.isSaving
        )
    }
}

@Composable
private fun ConsentRow(
    text: String,
    checked: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    bold: Boolean = false,
    tag: String? = null,
    onDetailClick: (() -> Unit)? = null
) {
    Row(
        modifier = modifier
            .fillMaxWidth()
            .height(DoljabiSize.ConsentRow)
            .clickable(role = Role.Checkbox, onClick = onClick),
        verticalAlignment = Alignment.CenterVertically
    ) {
        DoljabiCheckCircle(checked = checked)
        Text(
            text = text,
            modifier = Modifier.padding(start = DoljabiSpacing.Md),
            style = MaterialTheme.typography.bodyLarge,
            fontWeight = if (bold) FontWeight.Bold else FontWeight.Normal
        )
        if (tag != null) {
            Text(
                text = tag,
                modifier = Modifier
                    .padding(start = DoljabiSpacing.Sm)
                    .weight(1f),
                style = MaterialTheme.typography.bodySmall,
                color = DoljabiColor.TextSecondary
            )
        }
        if (onDetailClick != null) {
            IconButton(onClick = onDetailClick, modifier = Modifier.size(DoljabiSize.IconButton)) {
                Icon(
                    imageVector = DoljabiIcons.Back,
                    contentDescription = stringResource(R.string.lgn_terms_detail, text),
                    // 뒤로 아이콘을 뒤집어 > 로 쓴다
                    modifier = Modifier
                        .size(DoljabiSize.ButtonIcon)
                        .rotate(180f),
                    tint = DoljabiColor.TextSecondary
                )
            }
        }
    }
}

@Composable
private fun PermissionRow(name: String, description: String, modifier: Modifier = Modifier) {
    Row(
        modifier = modifier.padding(vertical = DoljabiSpacing.Xs),
        horizontalArrangement = Arrangement.spacedBy(DoljabiSpacing.Md)
    ) {
        Text(
            text = name,
            modifier = Modifier.width(DoljabiSize.PermissionName),
            style = MaterialTheme.typography.bodyMedium,
            fontWeight = FontWeight.Medium
        )
        Text(
            text = description,
            style = MaterialTheme.typography.bodyMedium,
            color = DoljabiColor.TextSecondary
        )
    }
}

@Preview(showBackground = true, widthDp = 360)
@Composable
private fun ConsentSheetContentPreview() {
    DoljabiTheme {
        ConsentSheetContent(
            state = ConsentSheetState(),
            onToggle = {},
            onToggleAll = {},
            onTermsClick = {},
            onAgreeClick = {},
            modifier = Modifier.padding(DoljabiSpacing.Xl)
        )
    }
}
