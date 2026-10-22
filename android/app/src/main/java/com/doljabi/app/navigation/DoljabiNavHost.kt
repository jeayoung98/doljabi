package com.doljabi.app.navigation

import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.navigation.NavHostController
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.navigation
import androidx.navigation.toRoute
import com.doljabi.app.feature.arc.ArchiveScreen
import com.doljabi.app.feature.arc.ProblemDetailScreen
import com.doljabi.app.feature.arc.VideoScreen
import com.doljabi.app.feature.bdy.BodyScreen
import com.doljabi.app.feature.bdy.PlusSplashScreen
import com.doljabi.app.feature.clm.RecordScreen
import com.doljabi.app.feature.fdb.AnalyzingScreen
import com.doljabi.app.feature.fdb.FeedbackScreen
import com.doljabi.app.feature.fdb.SavedScreen
import com.doljabi.app.feature.fdb.TopDetectedScreen
import com.doljabi.app.feature.hom.HomeScreen
import com.doljabi.app.feature.ldb.RankingScreen
import com.doljabi.app.feature.lgn.LoginScreen
import com.doljabi.app.feature.my.MyPageScreen
import com.doljabi.app.feature.onb.OnboardingScreen
import com.doljabi.app.feature.prb.ProblemScreen
import com.doljabi.app.feature.set.ColorSelectScreen
import com.doljabi.app.feature.set.HoldDetectScreen
import com.doljabi.app.feature.set.HoldSelectScreen
import com.doljabi.app.feature.set.LevelScreen
import com.doljabi.app.feature.set.SetupGuideScreen

// 자리 표시 화면에서 쓰는 가짜 id. 서버 연결 뒤에는 각 화면이 실제 id 를 넘긴다
private const val DEMO_PROBLEM_ID = 1L
private const val DEMO_ATTEMPT_ID = 1L

@Composable
fun DoljabiNavHost(navController: NavHostController, modifier: Modifier = Modifier) {
    val back: () -> Unit = { navController.popBackStack() }
    val openMyPage: () -> Unit = { navController.navigateToMyPage() }

    NavHost(navController = navController, startDestination = AuthGraph, modifier = modifier) {
        // 진입
        navigation<AuthGraph>(startDestination = LoginRoute) {
            composable<LoginRoute> {
                LoginScreen(
                    onNewUserClick = {
                        navController.navigate(OnboardingRoute) {
                            popUpTo<LoginRoute> { inclusive = true }
                        }
                    },
                    onExistingUserClick = { navController.navigateToHome() }
                )
            }
            composable<OnboardingRoute> {
                OnboardingScreen(onDoneClick = { navController.navigateToHome() })
            }
        }

        // 하단 탭
        composable<HomeRoute> {
            HomeScreen(
                onProblemClick = { navController.navigate(ProblemRoute(DEMO_PROBLEM_ID)) },
                onMyClick = openMyPage
            )
        }
        composable<RankingRoute> {
            RankingScreen(onMyClick = openMyPage)
        }
        composable<ArchiveRoute> {
            ArchiveScreen(
                onProblemClick = { navController.navigate(ProblemDetailRoute(DEMO_PROBLEM_ID)) },
                onMyClick = openMyPage
            )
        }
        composable<BodyRoute> {
            BodyScreen(
                onPlusClick = { navController.navigate(PlusSplashRoute) },
                onMyClick = openMyPage
            )
        }

        // 오르기 · 새 문제 등록
        composable<SetupGuideRoute> { entry ->
            val retryProblemId = entry.toRoute<SetupGuideRoute>().retryProblemId
            SetupGuideScreen(
                onDoneClick = {
                    if (retryProblemId != null) {
                        navController.navigate(RecordRoute(retryProblemId)) {
                            popUpTo<SetupGuideRoute> { inclusive = true }
                        }
                    } else {
                        navController.navigate(HoldDetectRoute)
                    }
                },
                onBackClick = back
            )
        }
        composable<HoldDetectRoute> {
            HoldDetectScreen(
                onDoneClick = { navController.navigate(ColorSelectRoute) },
                onBackClick = back
            )
        }
        composable<ColorSelectRoute> {
            ColorSelectScreen(
                onNextClick = { navController.navigate(HoldSelectRoute) },
                onBackClick = back
            )
        }
        composable<HoldSelectRoute> {
            HoldSelectScreen(
                onDoneClick = { navController.navigate(LevelRoute) },
                onBackClick = back
            )
        }
        composable<LevelRoute> {
            LevelScreen(
                // 등록을 마치면 등록 과정을 지워서 문제 페이지에서 뒤로 가기 = 홈
                onRegisterClick = {
                    navController.navigate(ProblemRoute(DEMO_PROBLEM_ID)) {
                        popUpTo<SetupGuideRoute> { inclusive = true }
                    }
                },
                onBackClick = back
            )
        }

        // 오르기 · 문제 · 녹화 · 피드백
        composable<ProblemRoute> { entry ->
            val problemId = entry.toRoute<ProblemRoute>().problemId
            ProblemScreen(
                onClimbClick = { navController.navigate(RecordRoute(problemId)) },
                onBackClick = back,
                onMyClick = openMyPage
            )
        }
        composable<RecordRoute> { entry ->
            val problemId = entry.toRoute<RecordRoute>().problemId
            RecordScreen(
                onStopClick = { navController.navigate(SavedRoute(problemId, DEMO_ATTEMPT_ID)) },
                onTopDetect = {
                    navController.navigate(TopDetectedRoute(problemId, DEMO_ATTEMPT_ID))
                },
                onCameraMove = { navController.redoSetup(problemId) },
                onBackClick = back
            )
        }
        composable<TopDetectedRoute> { entry ->
            val problemId = entry.toRoute<TopDetectedRoute>().problemId
            TopDetectedScreen(
                onCameraStill = { navController.retryClimb(problemId) },
                onCameraShake = { navController.redoSetup(problemId) }
            )
        }
        composable<SavedRoute> { entry ->
            val route = entry.toRoute<SavedRoute>()
            SavedScreen(
                onNextPoseClick = {
                    navController.navigate(AnalyzingRoute(route.problemId, route.attemptId))
                },
                onRetryClick = { navController.retryClimb(route.problemId) },
                onBackClick = back
            )
        }
        composable<AnalyzingRoute> { entry ->
            val route = entry.toRoute<AnalyzingRoute>()
            AnalyzingScreen(
                // 분석 대기는 기록에서 지워서 결과에서 뒤로 가기 = 저장 완료
                onAnalysisComplete = {
                    navController.navigate(FeedbackRoute(route.problemId, route.attemptId)) {
                        popUpTo<AnalyzingRoute> { inclusive = true }
                    }
                },
                onRetryClick = { navController.retryClimb(route.problemId) },
                onBackClick = back
            )
        }
        composable<FeedbackRoute> { entry ->
            val route = entry.toRoute<FeedbackRoute>()
            FeedbackScreen(
                onDoneClick = { navController.openProblemDetail(route.problemId) },
                onRetryClick = { navController.retryClimb(route.problemId) },
                onBackClick = back
            )
        }

        // 아카이브
        composable<ProblemDetailRoute> { entry ->
            val problemId = entry.toRoute<ProblemDetailRoute>().problemId
            ProblemDetailScreen(
                onVideoClick = { navController.navigate(VideoRoute(problemId, DEMO_ATTEMPT_ID)) },
                onRetryClick = { navController.navigate(ProblemRoute(problemId)) },
                onBackClick = back,
                onMyClick = openMyPage
            )
        }
        composable<VideoRoute> { entry ->
            val route = entry.toRoute<VideoRoute>()
            VideoScreen(
                onFeedbackClick = {
                    navController.navigate(FeedbackRoute(route.problemId, route.attemptId))
                },
                onBackClick = back,
                onMyClick = openMyPage
            )
        }

        // 신체 측정 · MY
        composable<PlusSplashRoute> {
            PlusSplashScreen(onBackClick = back)
        }
        composable<MyPageRoute> {
            MyPageScreen(
                onLogoutClick = { navController.navigateToLogin() },
                onBackClick = back
            )
        }
    }
}
