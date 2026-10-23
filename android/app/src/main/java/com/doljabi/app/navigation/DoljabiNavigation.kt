package com.doljabi.app.navigation

import androidx.navigation.NavController
import com.doljabi.app.core.designsystem.component.DoljabiTab

// 화면 이동 규칙. Notion 02 스크린 패스(v7)와 10/22 와이어프레임 수정(자동 저장 · 완등 자동 이동)을 따른다

// 로그인 · 온보딩을 마치면 진입 화면을 모두 지워서 홈에서 뒤로 가기 = 앱 종료
fun NavController.navigateToHome() {
    navigate(HomeDestination) {
        popUpTo<AuthGraph> { inclusive = true }
    }
}

// 로그아웃 · 탈퇴 · 로그인 풀림 → 로그인. 기록을 모두 지운다
// 진입 그래프의 첫 화면이 온보딩일 수도 있어서 그래프가 아니라 로그인 화면으로 바로 간다
fun NavController.navigateToLogin() {
    navigate(LoginDestination()) {
        popUpTo(graph.id) { inclusive = true }
    }
}

// 하단 탭. 오르기는 탭 화면이 아니라 거치 가이드부터 전체 화면 흐름을 연다
// 홈이 아닌 탭에서 뒤로 가기 = 홈
fun NavController.navigateToTab(tab: DoljabiTab) {
    val route: Any = when (tab) {
        DoljabiTab.Home -> HomeDestination

        DoljabiTab.Climb -> {
            navigate(SetupGuideDestination())
            return
        }

        DoljabiTab.Ranking -> RankingDestination

        DoljabiTab.Archive -> ArchiveDestination

        DoljabiTab.Body -> BodyDestination
    }
    navigate(route) {
        popUpTo<HomeDestination> { saveState = true }
        launchSingleTop = true
        restoreState = true
    }
}

fun NavController.navigateToMyPage() {
    navigate(MyPageDestination) { launchSingleTop = true }
}

// 다시 오르기 → 녹화 대기. 기록에 녹화 대기가 있으면 거기까지 돌아가고, 없으면(영상 → 피드백에서 온 경우) 새로 연다
fun NavController.retryClimb(problemId: Long) {
    if (!popBackStack<RecordDestination>(inclusive = false)) {
        navigate(RecordDestination(problemId))
    }
}

// 카메라가 움직였을 때 → 같은 문제로 거치만 다시. 거치를 마치면 녹화 대기로 돌아온다
fun NavController.redoSetup(problemId: Long) {
    navigate(SetupGuideDestination(retryProblemId = problemId)) {
        popUpTo<RecordDestination> { inclusive = true }
    }
}

// 피드백 결과 → 완료 → 문제 상세. 오르기 흐름을 지우고 아카이브 → 문제 상세 순서로 쌓는다
fun NavController.openProblemDetail(problemId: Long) {
    if (popBackStack<ProblemDetailDestination>(inclusive = false)) return
    navigate(ArchiveDestination) {
        popUpTo<HomeDestination>()
        launchSingleTop = true
    }
    navigate(ProblemDetailDestination(problemId))
}
