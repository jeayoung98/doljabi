package com.doljabi.auth;

import com.doljabi.common.ApiResponse;
import jakarta.validation.Valid;
import jakarta.validation.constraints.NotBlank;
import lombok.RequiredArgsConstructor;
import org.springframework.security.core.annotation.AuthenticationPrincipal;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/api/v1/auth")
@RequiredArgsConstructor
public class AuthController {

	private final AuthService authService;

	public record GoogleLoginRequest(@NotBlank String idToken) {
	}

	public record RefreshRequest(@NotBlank String refreshToken) {
	}

	/** 101. Google 로그인·자동 가입 */
	@PostMapping("/google")
	public ApiResponse<AuthService.LoginResponse> google(@Valid @RequestBody GoogleLoginRequest request) {
		AuthService.LoginResponse res = authService.googleLogin(request.idToken());
		return ApiResponse.ok(res.isNewUser() ? "가입이 완료되었습니다." : "로그인에 성공했습니다.", res);
	}

	/** 102. 토큰 재발급 */
	@PostMapping("/refresh")
	public ApiResponse<AuthService.Tokens> refresh(@Valid @RequestBody RefreshRequest request) {
		return ApiResponse.ok("토큰이 재발급되었습니다.", authService.refresh(request.refreshToken()));
	}

	/** 103. 로그아웃 */
	@PostMapping("/logout")
	public ApiResponse<Void> logout(@AuthenticationPrincipal AuthUser user) {
		authService.logout(user.userId());
		return ApiResponse.ok("로그아웃되었습니다.", null);
	}
}
