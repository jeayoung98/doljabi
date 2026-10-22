package com.doljabi.auth;

import com.doljabi.common.ApiResponse;
import com.doljabi.user.WithdrawCleanupScheduler;
import jakarta.validation.Valid;
import jakarta.validation.constraints.NotBlank;
import lombok.RequiredArgsConstructor;
import org.springframework.context.annotation.Profile;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

/**
 * local 프로필 전용. Google ID 토큰 없이 googleSub 만으로 로그인해 Swagger 에서 나머지 API 를 시험한다.
 * ponytail: 서버(dev/prod) 프로필에서는 빈 자체가 안 뜬다. Google OAuth 등록이 끝나면 지워도 된다.
 */
@Profile("local")
@RestController
@RequestMapping("/api/v1/auth")
@RequiredArgsConstructor
public class DevAuthController {

	private final AuthService authService;
	private final WithdrawCleanupScheduler withdrawCleanupScheduler;

	public record DevLoginRequest(@NotBlank String googleSub, String email) {
	}

	@PostMapping("/dev-login")
	public ApiResponse<AuthService.LoginResponse> devLogin(@Valid @RequestBody DevLoginRequest request) {
		AuthService.LoginResponse res = authService.login(request.googleSub(), request.email());
		return ApiResponse.ok(res.isNewUser() ? "가입이 완료되었습니다." : "로그인에 성공했습니다.", res);
	}

	/** 탈퇴 30일 삭제 스케줄러를 지금 실행 (로컬 테스트용). 삭제된 회원 수를 돌려준다. */
	@PostMapping("/dev-withdraw-cleanup")
	public ApiResponse<Integer> devWithdrawCleanup() {
		return ApiResponse.ok("탈퇴 삭제 스케줄러를 실행했습니다.", withdrawCleanupScheduler.cleanup());
	}
}
