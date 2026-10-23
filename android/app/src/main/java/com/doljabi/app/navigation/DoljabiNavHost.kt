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
import com.doljabi.app.feature.bdy.PrecisionAnalysisScreen
import com.doljabi.app.feature.clm.RecordScreen
import com.doljabi.app.feature.fdb.AnalyzingScreen
import com.doljabi.app.feature.fdb.FeedbackScreen
import com.doljabi.app.feature.fdb.SavedScreen
import com.doljabi.app.feature.fdb.TopDetectedScreen
import com.doljabi.app.feature.hom.HomeScreen
import com.doljabi.app.feature.ldb.RankingScreen
import com.doljabi.app.feature.lgn.LoginRoute
import com.doljabi.app.feature.lgn.TermsScreen
import com.doljabi.app.feature.lgn.TermsType
import com.doljabi.app.feature.my.MyPageScreen
import com.doljabi.app.feature.onb.OnboardingRoute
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
fun DoljabiNavHost(
    navController: NavHostController,
    start: AppStart,
    onLogout: () -> Unit,
    modifier: Modifier = Modifier
) {
    val back: () -> Unit = { navController.popBackStack() }
    val openMyPage: () -> Unit = { navController.navigateToMyPage() }

    val startDestination: Any = if (start == AppStart.Home) HomeDestination else AuthGraph
    val authStart: Any = when (start) {
        AppStart.Onboarding -> OnboardingDestination
        AppStart.Consent -> LoginDestination(consentPending = true)
        else -> LoginDestination()
    }

    NavHost(
        navController = navController,
        startDestination = startDestination,
        modifier = modifier
    ) {
        // 진입
        navigation<AuthGraph>(startDestination = authStart) {
            composable<LoginDestination> {
                LoginRoute(
                    onLoginToHome = { navController.navigateToHome() },
                    onLoginToOnboarding = {
                        navController.navigate(OnboardingDestination) {
                            popUpTo<LoginDestination> { inclusive = true }
                        }
                    },
                    onTermsClick = { type -> navController.navigate(TermsDestination(type.name)) }
                )
            }
            composable<OnboardingDestination> {
                OnboardingRoute(
                    onLaterClick = { navController.navigateToHome() },
                    // 정밀 분석에서 뒤로 가면 홈 (스크린 패스 BDY-003 ②)
                    onNowClick = {
                        navController.navigateToHome()
                        navController.navigate(PrecisionAnalysisDestination)
                    }
                )
            }
        }
        composable<TermsDestination> { entry ->
            TermsScreen(
                type = TermsType.valueOf(entry.toRoute<TermsDestination>().type),
                onBackClick = back
            )
        }

        // 하단 탭
        composable<HomeDestination> {
            HomeScreen(
                onProblemClick = { navController.navigate(ProblemDestination(DEMO_PROBLEM_ID)) },
                onMyClick = openMyPage
            )
        }
        composable<RankingDestination> {
            RankingScreen(onMyClick = openMyPage)
        }
        composable<ArchiveDestination> {
            ArchiveScreen(
                onProblemClick = {
                    navController.navigate(ProblemDetailDestination(DEMO_PROBLEM_ID))
                },
                onMyClick = openMyPage
            )
        }
        composable<BodyDestination> {
            BodyScreen(
                onPlusClick = { navController.navigate(PlusSplashDestination) },
                onMyClick = openMyPage
            )
        }

        // 오르기 · 새 문제 등록
        composable<SetupGuideDestination> { entry ->
            val retryProblemId = entry.toRoute<SetupGuideDestination>().retryProblemId
            SetupGuideScreen(
                onDoneClick = {
                    if (retryProblemId != null) {
                        navController.navigate(RecordDestination(retryProblemId)) {
                            popUpTo<SetupGuideDestination> { inclusive = true }
                        }
                    } else {
                        navController.navigate(HoldDetectDestination)
                    }
                },
                onBackClick = back
            )
        }
        composable<HoldDetectDestination> {
            HoldDetectScreen(
                onDoneClick = { navController.navigate(ColorSelectDestination) },
                onBackClick = back
            )
        }
        composable<ColorSelectDestination> {
            ColorSelectScreen(
                onNextClick = { navController.navigate(HoldSelectDestination) },
                onBackClick = back
            )
        }
        composable<HoldSelectDestination> {
            HoldSelectScreen(
                onDoneClick = { navController.navigate(LevelDestination) },
                onBackClick = back
            )
        }
        composable<LevelDestination> {
            LevelScreen(
                // 등록을 마치면 등록 과정을 지워서 문제 페이지에서 뒤로 가기 = 홈
                onRegisterClick = {
                    navController.navigate(ProblemDestination(DEMO_PROBLEM_ID)) {
                        popUpTo<SetupGuideDestination> { inclusive = true }
                    }
                },
                onBackClick = back
            )
        }

        // 오르기 · 문제 · 녹화 · 피드백
        composable<ProblemDestination> { entry ->
            val problemId = entry.toRoute<ProblemDestination>().problemId
            ProblemScreen(
                onClimbClick = { navController.navigate(RecordDestination(problemId)) },
                onBackClick = back,
                onMyClick = openMyPage
            )
        }
        composable<RecordDestination> { entry ->
            val problemId = entry.toRoute<RecordDestination>().problemId
            RecordScreen(
                onStopClick = {
                    navController.navigate(SavedDestination(problemId, DEMO_ATTEMPT_ID))
                },
                onTopDetect = {
                    navController.navigate(TopDetectedDestination(problemId, DEMO_ATTEMPT_ID))
                },
                onCameraMove = { navController.redoSetup(problemId) },
                onBackClick = back
            )
        }
        composable<TopDetectedDestination> { entry ->
            val problemId = entry.toRoute<TopDetectedDestination>().problemId
            TopDetectedScreen(
                onCameraStill = { navController.retryClimb(problemId) },
                onCameraShake = { navController.redoSetup(problemId) }
            )
        }
        composable<SavedDestination> { entry ->
            val route = entry.toRoute<SavedDestination>()
            SavedScreen(
                onNextPoseClick = {
                    navController.navigate(AnalyzingDestination(route.problemId, route.attemptId))
                },
                onRetryClick = { navController.retryClimb(route.problemId) },
                onBackClick = back
            )
        }
        composable<AnalyzingDestination> { entry ->
            val route = entry.toRoute<AnalyzingDestination>()
            AnalyzingScreen(
                // 분석 대기는 기록에서 지워서 결과에서 뒤로 가기 = 저장 완료
                onAnalysisComplete = {
                    navController.navigate(FeedbackDestination(route.problemId, route.attemptId)) {
                        popUpTo<AnalyzingDestination> { inclusive = true }
                    }
                },
                onRetryClick = { navController.retryClimb(route.problemId) },
                onBackClick = back
            )
        }
        composable<FeedbackDestination> { entry ->
            val route = entry.toRoute<FeedbackDestination>()
            FeedbackScreen(
                onDoneClick = { navController.openProblemDetail(route.problemId) },
                onRetryClick = { navController.retryClimb(route.problemId) },
                onBackClick = back
            )
        }

        // 아카이브
        composable<ProblemDetailDestination> { entry ->
            val problemId = entry.toRoute<ProblemDetailDestination>().problemId
            ProblemDetailScreen(
                onVideoClick = {
                    navController.navigate(VideoDestination(problemId, DEMO_ATTEMPT_ID))
                },
                onRetryClick = { navController.navigate(ProblemDestination(problemId)) },
                onBackClick = back,
                onMyClick = openMyPage
            )
        }
        composable<VideoDestination> { entry ->
            val route = entry.toRoute<VideoDestination>()
            VideoScreen(
                onFeedbackClick = {
                    navController.navigate(FeedbackDestination(route.problemId, route.attemptId))
                },
                onBackClick = back,
                onMyClick = openMyPage
            )
        }

        // 신체 측정 · MY
        composable<PlusSplashDestination> {
            PlusSplashScreen(onBackClick = back)
        }
        composable<PrecisionAnalysisDestination> {
            PrecisionAnalysisScreen(onBackClick = back)
        }
        composable<MyPageDestination> {
            MyPageScreen(
                onLogoutClick = {
                    onLogout()
                    navController.navigateToLogin()
                },
                onBackClick = back
            )
        }
    }
}
