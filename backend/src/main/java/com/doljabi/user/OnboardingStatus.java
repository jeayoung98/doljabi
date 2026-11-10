package com.doljabi.user;

/** 로그인·내 정보 응답의 onboarding 객체. 셋 다 true 면 completed. */
public record OnboardingStatus(boolean nicknameSet, boolean consentDone, boolean bodyProfileDone, boolean completed) {

	public static OnboardingStatus of(boolean nicknameSet, boolean consentDone, boolean bodyProfileDone) {
		return new OnboardingStatus(nicknameSet, consentDone, bodyProfileDone,
				nicknameSet && consentDone && bodyProfileDone);
	}
}
