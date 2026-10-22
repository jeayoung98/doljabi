package com.doljabi.app.navigation

import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.navigation.NavDestination
import androidx.navigation.NavDestination.Companion.hasRoute
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController
import com.doljabi.app.core.designsystem.component.DoljabiTab
import com.doljabi.app.core.designsystem.component.DoljabiTabBar
import com.doljabi.app.core.designsystem.theme.DoljabiSpacing

// 앱 전체 틀. 화면 위에 하단 탭바를 띄운다. 탭바는 탭 화면(홈 · 랭킹 · 아카이브 · 신체 정보)에서만 보인다
@Composable
fun DoljabiApp(modifier: Modifier = Modifier) {
    val navController = rememberNavController()
    val backStackEntry by navController.currentBackStackEntryAsState()
    val currentTab = backStackEntry?.destination?.toTab()

    Box(modifier = modifier.fillMaxSize()) {
        DoljabiNavHost(navController = navController)
        if (currentTab != null) {
            DoljabiTabBar(
                selectedTab = currentTab,
                onTabClick = { tab -> navController.navigateToTab(tab) },
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .navigationBarsPadding()
                    .padding(bottom = DoljabiSpacing.Xxl)
            )
        }
    }
}

private fun NavDestination.toTab(): DoljabiTab? = when {
    hasRoute<HomeRoute>() -> DoljabiTab.Home
    hasRoute<RankingRoute>() -> DoljabiTab.Ranking
    hasRoute<ArchiveRoute>() -> DoljabiTab.Archive
    hasRoute<BodyRoute>() -> DoljabiTab.Body
    else -> null
}
