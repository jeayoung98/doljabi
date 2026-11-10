package com.doljabi.auth;

import java.lang.annotation.ElementType;
import java.lang.annotation.Retention;
import java.lang.annotation.RetentionPolicy;
import java.lang.annotation.Target;

/** 붙은 컨트롤러(또는 메서드)는 온보딩 완료 회원만 호출할 수 있다. 아니면 403 ONBOARDING_REQUIRED. */
@Target({ ElementType.TYPE, ElementType.METHOD })
@Retention(RetentionPolicy.RUNTIME)
public @interface OnboardingRequired {
}
