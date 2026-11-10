package com.doljabi.auth;

import com.doljabi.common.ApiException;
import com.doljabi.common.ErrorCode;
import com.doljabi.user.OnboardingStatus;
import com.doljabi.user.User;
import com.doljabi.user.UserRepository;
import com.doljabi.user.UserService;
import com.doljabi.user.UserStatus;
import lombok.RequiredArgsConstructor;
import org.springframework.stereotype.Service;

/**
 * 로그인·재발급·로그아웃. DB 작업은 UserService(트랜잭션) 가 하고, 커밋이 끝난 뒤 여기서 토큰을 발급하고 Redis 에 저장한다.
 * (로그인 API 처리 순서 8→9: "DB 커밋 이후 Redis 저장")
 */
@Service
@RequiredArgsConstructor
public class AuthService {

	private final GoogleIdTokenVerifier googleVerifier;
	private final UserService userService;
	private final UserRepository userRepository;
	private final TokenService tokenService;
	private final RefreshTokenStore refreshTokenStore;

	public record Tokens(String accessToken, String refreshToken) {
	}

	public record LoginResponse(String accessToken, String refreshToken, boolean isNewUser, boolean restored,
			OnboardingStatus onboarding) {
	}

	public LoginResponse googleLogin(String idToken) {
		GoogleIdTokenVerifier.GoogleUser google = googleVerifier.verify(idToken);
		return login(google.sub(), google.email());
	}

	/** Google 검증을 뺀 로그인 본체. local 프로필의 dev-login 도 이걸 쓴다. */
	public LoginResponse login(String googleSub, String email) {
		UserService.LoginResult result = userService.loginOrSignUp(googleSub, email);
		OnboardingStatus onboarding = userService.onboardingStatusOf(result.user().getId());
		Tokens tokens = issueAndStore(result.user().getId());
		return new LoginResponse(tokens.accessToken(), tokens.refreshToken(),
				result.isNewUser(), result.restored(), onboarding);
	}

	public Tokens refresh(String refreshToken) {
		Long userId = tokenService.parseRefresh(refreshToken);
		User user = userRepository.findById(userId)
				.filter(u -> u.getStatus() == UserStatus.ACTIVE)
				.orElseThrow(() -> new ApiException(ErrorCode.UNAUTHORIZED));
		if (!refreshTokenStore.matches(user.getId(), refreshToken)) {
			throw new ApiException(ErrorCode.INVALID_REFRESH_TOKEN);
		}
		return issueAndStore(user.getId());   // 회전: 이전 Refresh 토큰은 즉시 무효
	}

	public void logout(Long userId) {
		refreshTokenStore.delete(userId);   // 이미 없어도 200 (멱등)
	}

	private Tokens issueAndStore(Long userId) {
		String access = tokenService.issueAccess(userId);
		String refresh = tokenService.issueRefresh(userId);
		refreshTokenStore.save(userId, refresh);
		return new Tokens(access, refresh);
	}
}
