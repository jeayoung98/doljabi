package com.doljabi.app.navigation

import kotlinx.serialization.Serializable

// 화면 이동 주소. 화면 하나 = 라우트 하나 (S15P31A203-111)
// - 상태 접미사(B · C · S · X)는 라우트가 아니라 그 화면의 UiState 로 처리한다. 예외: FDB-001S · FDB-001B
// - 팝업 · 시트(-(00N))는 라우트가 아니라 그 화면 안에서 띄운다
// - SPL-001 은 시스템 스플래시라 라우트가 없다 (MainActivity)
// - 2차 화면(BDY-003 ~ BDY-006, HIP-*)은 아직 없다
// 문제 · 시도 id 는 서버 API 가 정해지면 타입을 맞춘다

// 진입 (로그인 전)
@Serializable
data object AuthGraph

@Serializable
data object LoginRoute // LGN-001 (+ LGN-001-(001)(002)(003) 시트)

@Serializable
data object OnboardingRoute // ONB-001 (+ ONB-001-(001) 시트)

// 하단 탭
@Serializable
data object HomeRoute // HOM-001

@Serializable
data object RankingRoute // LDB-001 (2차, 자리만)

@Serializable
data object ArchiveRoute // ARC-001

@Serializable
data object BodyRoute // BDY-001

// 오르기 · 새 문제 등록. retryProblemId 가 있으면 같은 문제로 거치만 다시 한다 (카메라 이동 · 흔들림)
@Serializable
data class SetupGuideRoute(val retryProblemId: Long? = null) // SET-001

@Serializable
data object HoldDetectRoute // SET-002

@Serializable
data object ColorSelectRoute // SET-003

@Serializable
data object HoldSelectRoute // SET-004

@Serializable
data object LevelRoute // SET-005

// 오르기 · 문제 · 녹화 · 피드백
@Serializable
data class ProblemRoute(val problemId: Long) // PRB-001

@Serializable
data class RecordRoute(val problemId: Long) // CLM-001 (+ CLM-001B 녹화 중, CLM-001-(001)(002) 팝업)

@Serializable
data class TopDetectedRoute(val problemId: Long, val attemptId: Long) // FDB-001S 완등

@Serializable
data class SavedRoute(val problemId: Long, val attemptId: Long) // FDB-001B 자동 저장 완료

@Serializable
data class AnalyzingRoute(val problemId: Long, val attemptId: Long) // FDB-002 (+ FDB-002X 실패)

@Serializable
data class FeedbackRoute(val problemId: Long, val attemptId: Long) // FDB-003 (+ FDB-003B)

// 아카이브
@Serializable
data class ProblemDetailRoute(val problemId: Long) // ARC-002

@Serializable
data class VideoRoute(val problemId: Long, val attemptId: Long) // ARC-003

// 신체 측정 · MY
@Serializable
data object PlusSplashRoute // BDY-002

@Serializable
data object MyPageRoute // MY-001 (+ MY-001-(001)(002) 팝업)
