package com.doljabi.app.core.network

import java.io.IOException

// 서버 연결 실패를 화면까지 올리는 예외. ViewModel 에서 잡아 UiState 의 에러로 바꾼다
sealed class ApiException(message: String, cause: Throwable? = null) : Exception(message, cause) {

    // 서버가 오류 응답을 준 경우. code 는 ErrorCode 의 값
    class Server(val status: Int, val code: String, message: String) : ApiException(message)

    // 인터넷이 끊겼거나 서버에 닿지 못한 경우
    class Network(cause: IOException) : ApiException("인터넷 연결을 확인해 주세요", cause)

    // 응답 모양이 명세와 다른 경우 (data 가 비어 있는 등)
    class InvalidResponse(message: String) : ApiException(message)
}

// 공통 명세와 계정 · 회원 API 의 오류 코드
object ErrorCode {
    const val INVALID_REQUEST = "INVALID_REQUEST"
    const val UNAUTHORIZED = "UNAUTHORIZED"
    const val TOKEN_EXPIRED = "TOKEN_EXPIRED"
    const val ONBOARDING_REQUIRED = "ONBOARDING_REQUIRED"
    const val FORBIDDEN = "FORBIDDEN"
    const val NOT_FOUND = "NOT_FOUND"
    const val INTERNAL_ERROR = "INTERNAL_ERROR"
    const val INVALID_GOOGLE_TOKEN = "INVALID_GOOGLE_TOKEN"
    const val GOOGLE_UNAVAILABLE = "GOOGLE_UNAVAILABLE"
    const val INVALID_REFRESH_TOKEN = "INVALID_REFRESH_TOKEN"
    const val CONSENT_REQUIRED = "CONSENT_REQUIRED"
    const val NICKNAME_DUPLICATED = "NICKNAME_DUPLICATED"
    const val INVALID_NICKNAME = "INVALID_NICKNAME"
    const val INVALID_BODY_PROFILE = "INVALID_BODY_PROFILE"

    // 서버가 오류 본문 없이 실패했을 때
    const val UNKNOWN = "UNKNOWN"
}
