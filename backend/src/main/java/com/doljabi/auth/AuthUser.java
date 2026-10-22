package com.doljabi.auth;

/** 인증된 요청의 주체. 컨트롤러에서 @AuthenticationPrincipal AuthUser 로 받는다. */
public record AuthUser(Long userId, boolean onboardingCompleted) {
}
