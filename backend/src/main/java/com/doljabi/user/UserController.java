package com.doljabi.user;

import com.doljabi.auth.AuthUser;
import com.doljabi.auth.RefreshTokenStore;
import com.doljabi.common.ApiResponse;
import com.doljabi.common.Times;
import com.doljabi.leaderboard.LeaderboardCache;
import jakarta.validation.Valid;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.Size;
import lombok.RequiredArgsConstructor;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.security.core.annotation.AuthenticationPrincipal;
import org.springframework.web.bind.annotation.DeleteMapping;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.PutMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

import java.time.OffsetDateTime;

@RestController
@RequestMapping("/api/v1/users")
@RequiredArgsConstructor
public class UserController {

	private final UserService userService;
	private final RefreshTokenStore refreshTokenStore;
	private final LeaderboardCache leaderboardCache;

	public record MeResponse(Long userId, String nickname, String email, UserStatus status,
			OnboardingStatus onboarding, OffsetDateTime createdAt) {
	}

	/** 201. 내 정보 조회 */
	@GetMapping("/me")
	public ApiResponse<MeResponse> me(@AuthenticationPrincipal AuthUser auth) {
		User user = userService.getUser(auth.userId());
		OnboardingStatus onboarding = userService.onboardingStatusOf(auth.userId());
		return ApiResponse.ok("조회에 성공했습니다.", new MeResponse(
				user.getId(), user.getNickname(), user.getEmail(), user.getStatus(),
				onboarding, Times.kst(user.getCreatedAt())));
	}

	/** 202. 닉네임 중복 확인 */
	@GetMapping("/nickname/check")
	public ApiResponse<UserService.NicknameCheck> checkNickname(@AuthenticationPrincipal AuthUser auth,
			@RequestParam String nickname) {
		UserService.NicknameCheck result = userService.checkNickname(auth.userId(), nickname);
		String message = result.available() ? "사용할 수 있는 닉네임입니다."
				: "DUPLICATED".equals(result.reason()) ? "이미 사용 중인 닉네임입니다."
				: "닉네임 형식이 올바르지 않습니다.";
		return ApiResponse.ok(message, result);
	}

	public record NicknameRequest(@NotBlank String nickname) {
	}

	public record NicknameResponse(String nickname, boolean onboardingCompleted) {
	}

	/** 203. 닉네임 등록·변경 */
	@PutMapping("/me/nickname")
	public ApiResponse<NicknameResponse> changeNickname(@AuthenticationPrincipal AuthUser auth,
			@Valid @RequestBody NicknameRequest request) {
		OnboardingStatus status = userService.changeNickname(auth.userId(), request.nickname());
		return ApiResponse.ok("닉네임이 저장되었습니다.",
				new NicknameResponse(request.nickname().strip(), status.completed()));
	}

	public record WithdrawResponse(OffsetDateTime withdrawRequestedAt, OffsetDateTime scheduledDeleteAt) {
	}

	/** 205. 회원 탈퇴 (30일 유예). 커밋 뒤 Refresh 토큰 폐기 + 리더보드 캐시 전체 삭제 (명세 801). */
	@DeleteMapping("/me")
	public ApiResponse<WithdrawResponse> withdraw(@AuthenticationPrincipal AuthUser auth) {
		UserService.WithdrawResult r = userService.withdraw(auth.userId());
		refreshTokenStore.delete(auth.userId());
		leaderboardCache.evictAll();
		return ApiResponse.ok("탈퇴가 접수되었습니다. 30일 안에 다시 로그인하면 복구됩니다.",
				new WithdrawResponse(Times.kst(r.withdrawRequestedAt()), Times.kst(r.scheduledDeleteAt())));
	}

	public record ConsentRequest(@NotBlank @Size(max = 20) String version,
			@NotNull Boolean bodyInfo, @NotNull Boolean videoStorage) {
	}

	public record ConsentResponse(OffsetDateTime agreedAt, boolean onboardingCompleted) {
	}

	/** 204. 개인정보 수집 동의 저장 (201) */
	@PostMapping("/me/consents")
	public ResponseEntity<ApiResponse<ConsentResponse>> saveConsents(@AuthenticationPrincipal AuthUser auth,
			@Valid @RequestBody ConsentRequest request) {
		UserService.ConsentResult result = userService.saveConsents(
				auth.userId(), request.version(), request.bodyInfo(), request.videoStorage());
		return ResponseEntity.status(HttpStatus.CREATED).body(ApiResponse.created("동의가 저장되었습니다.",
				new ConsentResponse(Times.kst(result.agreedAt()), result.onboardingCompleted())));
	}
}
