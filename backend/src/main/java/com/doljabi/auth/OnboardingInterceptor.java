package com.doljabi.auth;

import com.doljabi.common.ApiException;
import com.doljabi.common.ErrorCode;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;
import org.springframework.security.core.Authentication;
import org.springframework.security.core.context.SecurityContextHolder;
import org.springframework.stereotype.Component;
import org.springframework.web.method.HandlerMethod;
import org.springframework.web.servlet.HandlerInterceptor;

/** @OnboardingRequired 가 붙은 핸들러를 온보딩 미완료 회원이 부르면 막는다. */
@Component
public class OnboardingInterceptor implements HandlerInterceptor {

	@Override
	public boolean preHandle(HttpServletRequest request, HttpServletResponse response, Object handler) {
		if (!(handler instanceof HandlerMethod method)) {
			return true;
		}
		boolean required = method.hasMethodAnnotation(OnboardingRequired.class)
				|| method.getBeanType().isAnnotationPresent(OnboardingRequired.class);
		if (!required) {
			return true;
		}
		Authentication auth = SecurityContextHolder.getContext().getAuthentication();
		if (auth != null && auth.getPrincipal() instanceof AuthUser user && !user.onboardingCompleted()) {
			throw new ApiException(ErrorCode.ONBOARDING_REQUIRED);
		}
		return true;
	}
}
