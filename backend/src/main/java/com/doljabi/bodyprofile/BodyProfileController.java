package com.doljabi.bodyprofile;

import com.doljabi.attempt.VideoStorage;
import com.doljabi.auth.AuthUser;
import com.doljabi.common.ApiResponse;
import com.doljabi.common.Times;
import jakarta.validation.Valid;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.Size;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.security.core.annotation.AuthenticationPrincipal;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.PutMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import java.math.BigDecimal;
import java.time.OffsetDateTime;
import java.util.List;

@Slf4j
@RestController
@RequestMapping("/api/v1/users/me/body-profile")
@RequiredArgsConstructor
public class BodyProfileController {

	private final BodyProfileService bodyProfileService;
	private final VideoStorage videoStorage;

	public record Tpose(boolean uploaded, String imageUrl, OffsetDateTime uploadedAt) {
	}

	public record GetResponse(BigDecimal heightCm, BigDecimal weightKg, BigDecimal armSpanCm, boolean armSpanEstimated,
			BigDecimal gripStrengthKg, Short age, Gender gender, Tpose tpose, OffsetDateTime updatedAt) {
	}

	public record PutResponse(BigDecimal heightCm, BigDecimal weightKg, BigDecimal armSpanCm, boolean armSpanEstimated,
			BigDecimal gripStrengthKg, Short age, Gender gender, boolean onboardingCompleted, OffsetDateTime updatedAt) {
	}

	/** 301. 신체 정보 조회. T자 사진이 있으면 10분짜리 조회 URL 을 같이 준다. */
	@GetMapping
	public ApiResponse<GetResponse> get(@AuthenticationPrincipal AuthUser auth) {
		BodyProfile p = bodyProfileService.get(auth.userId());
		String imageUrl = p.getTposeImageKey() == null ? null
				: videoStorage.presignGet(p.getTposeImageKey(), BodyProfileService.TPOSE_URL_TTL).orElse(null);
		Tpose tpose = new Tpose(p.getTposeImageKey() != null, imageUrl, Times.kst(p.getTposeUploadedAt()));
		return ApiResponse.ok("조회에 성공했습니다.", new GetResponse(
				p.getHeightCm(), p.getWeightKg(), p.getArmSpanCm(), p.isArmSpanEstimated(),
				p.getGripStrengthKg(), p.getAge(), p.getGender(), tpose, Times.kst(p.getUpdatedAt())));
	}

	/** 302. 신체 정보 등록·수정 */
	@PutMapping
	public ApiResponse<PutResponse> put(@AuthenticationPrincipal AuthUser auth,
			@RequestBody BodyProfileService.Input request) {
		BodyProfileService.Saved saved = bodyProfileService.put(auth.userId(), request);
		BodyProfile p = saved.profile();
		return ApiResponse.ok("신체 정보가 저장되었습니다.", new PutResponse(
				p.getHeightCm(), p.getWeightKg(), p.getArmSpanCm(), p.isArmSpanEstimated(),
				p.getGripStrengthKg(), p.getAge(), p.getGender(), saved.onboardingCompleted(),
				Times.kst(p.getUpdatedAt())));
	}

	public record UploadUrlRequest(@NotBlank String contentType, @NotNull Long sizeBytes) {
	}

	public record UploadUrlResponse(String uploadUrl, String imageKey, OffsetDateTime expiresAt) {
	}

	/** 303. T자 사진 업로드 URL 발급. 200 은 발급이지 업로드 완료가 아니다. */
	@PostMapping("/tpose/upload-url")
	public ApiResponse<UploadUrlResponse> tposeUploadUrl(@AuthenticationPrincipal AuthUser auth,
			@Valid @RequestBody UploadUrlRequest request) {
		BodyProfileService.UploadUrl u = bodyProfileService.tposeUploadUrl(auth.userId(), request.contentType(), request.sizeBytes());
		return ApiResponse.ok("업로드 URL이 발급되었습니다.",
				new UploadUrlResponse(u.uploadUrl(), u.imageKey(), Times.kst(u.expiresAt())));
	}

	public record TposeRequest(@NotBlank @Size(max = 255) String imageKey) {
	}

	public record TposeResponse(boolean uploaded, OffsetDateTime uploadedAt) {
	}

	/** 304. T자 사진 등록·교체. 이전 객체는 커밋 뒤 지우고, 실패해도 응답에는 영향 없다. */
	@PutMapping("/tpose")
	public ApiResponse<TposeResponse> registerTpose(@AuthenticationPrincipal AuthUser auth,
			@Valid @RequestBody TposeRequest request) {
		BodyProfileService.TposeSaved s = bodyProfileService.registerTpose(auth.userId(), request.imageKey());
		if (s.previousKey() != null) {
			try {
				videoStorage.deleteObjects(List.of(s.previousKey()));
			}
			catch (RuntimeException e) {
				log.warn("이전 T자 사진 삭제 실패 key={}", s.previousKey(), e);
			}
		}
		return ApiResponse.ok(s.replaced() ? "T자 사진이 교체되었습니다." : "T자 사진이 등록되었습니다.",
				new TposeResponse(true, Times.kst(s.uploadedAt())));
	}
}
