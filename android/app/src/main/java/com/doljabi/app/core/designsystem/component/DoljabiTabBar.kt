package com.doljabi.app.core.designsystem.component

import androidx.annotation.StringRes
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Icon
import androidx.compose.material3.Surface
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.tooling.preview.Preview
import com.doljabi.app.R
import com.doljabi.app.core.designsystem.icon.DoljabiIcons
import com.doljabi.app.core.designsystem.theme.DoljabiColor
import com.doljabi.app.core.designsystem.theme.DoljabiElevation
import com.doljabi.app.core.designsystem.theme.DoljabiRadius
import com.doljabi.app.core.designsystem.theme.DoljabiSize
import com.doljabi.app.core.designsystem.theme.DoljabiSpacing
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// 하단 탭. 순서대로 탭바에 놓인다
enum class DoljabiTab(val icon: ImageVector, @param:StringRes val labelRes: Int) {
    Home(DoljabiIcons.TabHome, R.string.common_tab_home),
    Climb(DoljabiIcons.TabClimb, R.string.common_tab_climb),
    Ranking(DoljabiIcons.TabRanking, R.string.common_tab_ranking),
    Archive(DoljabiIcons.TabArchive, R.string.common_tab_archive),
    Body(DoljabiIcons.TabBody, R.string.common_tab_body)
}

// 하단 탭바. 화면 아래에 떠 있는 검정 알약, 선택한 탭은 흰 원
// 화면 아래 여백과 가운데 정렬은 쓰는 쪽(Scaffold 등)에서 정한다
@Composable
fun DoljabiTabBar(
    selectedTab: DoljabiTab,
    onTabClick: (DoljabiTab) -> Unit,
    modifier: Modifier = Modifier
) {
    Surface(
        modifier = modifier.height(DoljabiSize.TabBar),
        shape = RoundedCornerShape(DoljabiRadius.Full),
        color = DoljabiColor.Primary,
        shadowElevation = DoljabiElevation.Lg
    ) {
        Row(
            modifier = Modifier
                .padding(DoljabiSpacing.Xs)
                .selectableGroup(),
            horizontalArrangement = Arrangement.spacedBy(DoljabiSpacing.Sm)
        ) {
            DoljabiTab.entries.forEach { tab ->
                TabItem(
                    tab = tab,
                    selected = tab == selectedTab,
                    onClick = { onTabClick(tab) }
                )
            }
        }
    }
}

@Composable
private fun TabItem(
    tab: DoljabiTab,
    selected: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    Surface(
        selected = selected,
        onClick = onClick,
        modifier = modifier.size(DoljabiSize.TabBarItem),
        shape = CircleShape,
        color = if (selected) DoljabiColor.OnPrimary else DoljabiColor.Primary,
        contentColor = if (selected) DoljabiColor.Primary else DoljabiColor.OnPrimary
    ) {
        Box(contentAlignment = Alignment.Center) {
            Icon(
                imageVector = tab.icon,
                contentDescription = stringResource(tab.labelRes),
                modifier = Modifier.size(DoljabiSize.Icon)
            )
        }
    }
}

@Preview(showBackground = true)
@Composable
private fun TabBarPreview() {
    DoljabiTheme {
        DoljabiTabBar(
            selectedTab = DoljabiTab.Home,
            onTabClick = {},
            modifier = Modifier.padding(DoljabiSpacing.Lg)
        )
    }
}
