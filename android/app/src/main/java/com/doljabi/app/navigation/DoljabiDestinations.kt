package com.doljabi.app.navigation

import kotlinx.serialization.Serializable

// 화면 이동 주소(목적지). 화면 하나 = 목적지 하나 (S15P31A203-111)
// 이름 끝은 Destination. 화면 쪽 Composable 의 XxxRoute(README 화면 규칙)와 겹치지 않게 한다
// - 상태 접미사(B · C · S · X)는 라우트가 아니라 그 화면의 UiState 로 처리한다. 예외: FDB-001S · FDB-001B
// - 팝업 · 시트(-(00N))는 라우트가 아니라 그 화면 안에서 띄운다
// - SPL-001 은 시스템 스플래시라 라우트가 없다 (MainActivity)
// - 2차 화면(BDY-003 ~ BDY-006, HIP-*)은 아직 없다
// 문제 · 시도 id 는 서버 API 가 정해지면 타입을 맞춘다

// 진입 (로그인 전)
@Serializable
data object AuthGraph

// LGN-001 (+ LGN-001-(001)(002)(003) 시트)
// consentPending: 로그인은 했지만 약관 동의를 안 한 상태로 들어오면 동의 시트를 바로 띄운다
@Serializable
data class LoginDestination(val consentPending: Boolean = false)

// 약관 상세. type 은 TermsType 의 이름
@Serializable
data class TermsDestination(val type: String)

@Serializable
data object OnboardingDestination // ONB-001 (+ ONB-001-(001) 시트)

// 하단 탭
@Serializable
data object HomeDestination // HOM-001

@Serializable
data object RankingDestination // LDB-001 (2차, 자리만)

@Serializable
data object ArchiveDestination // ARC-001

@Serializable
data object BodyDestination // BDY-001

// 오르기 · 새 문제 등록. retryProblemId 가 있으면 같은 문제로 거치만 다시 한다 (카메라 이동 · 흔들림)
@Serializable
data class SetupGuideDestination(val retryProblemId: Long? = null) // SET-001

@Serializable
data object HoldDetectDestination // SET-002

@Serializable
data object ColorSelectDestination // SET-003

@Serializable
data object HoldSelectDestination // SET-004

@Serializable
data object LevelDestination // SET-005

// 오르기 · 문제 · 녹화 · 피드백
@Serializable
data class ProblemDestination(val problemId: Long) // PRB-001

@Serializable
// CLM-001 (+ CLM-001B 녹화 중, CLM-001-(001)(002) 팝업)
data class RecordDestination(val problemId: Long)

@Serializable
data class TopDetectedDestination(val problemId: Long, val attemptId: Long) // FDB-001S 완등

@Serializable
data class SavedDestination(val problemId: Long, val attemptId: Long) // FDB-001B 자동 저장 완료

@Serializable
data class AnalyzingDestination(val problemId: Long, val attemptId: Long) // FDB-002 (+ FDB-002X 실패)

@Serializable
data class FeedbackDestination(val problemId: Long, val attemptId: Long) // FDB-003 (+ FDB-003B)

// 아카이브
@Serializable
data class ProblemDetailDestination(val problemId: Long) // ARC-002

@Serializable
data class VideoDestination(val problemId: Long, val attemptId: Long) // ARC-003

// 신체 측정 · MY
@Serializable
data object PlusSplashDestination // BDY-002

@Serializable
data object PrecisionAnalysisDestination // BDY-003 정밀 분석 (2차, 자리만)

@Serializable
data object MyPageDestination // MY-001 (+ MY-001-(001)(002) 팝업)
