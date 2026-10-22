package com.doljabi.bodyprofile;

import com.doljabi.attempt.VideoStorage;
import com.doljabi.common.ApiException;
import com.doljabi.common.ErrorCode;
import com.doljabi.user.User;
import com.doljabi.user.UserService;
import lombok.RequiredArgsConstructor;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.math.BigDecimal;
import java.math.RoundingMode;
import java.time.Duration;
import java.time.Instant;
import java.util.Map;
import java.util.UUID;

@Service
@RequiredArgsConstructor
@Transactional
public class BodyProfileService {

	static final long TPOSE_MAX_BYTES = 10L * 1024 * 1024;              // 10MB (명세 303)
	public static final Duration TPOSE_URL_TTL = Duration.ofMinutes(10);  // 업로드·조회 URL 수명
	private static final Map<String, String> IMAGE_EXT = Map.of("image/jpeg", "jpg", "image/png", "png");

	private final BodyProfileRepository bodyProfileRepository;
	private final UserService userService;
	private final VideoStorage videoStorage;

	/** PUT 요청 본문. gender 는 값 오류를 422 로 내리기 위해 문자열로 받는다. */
	public record Input(BigDecimal heightCm, BigDecimal weightKg, BigDecimal armSpanCm,
			BigDecimal gripStrengthKg, Integer age, String gender) {
	}

	public record Saved(BodyProfile profile, boolean onboardingCompleted) {
	}

	@Transactional(readOnly = true)
	public BodyProfile get(Long userId) {
		return bodyProfileRepository.findById(userId)
				.orElseThrow(() -> new ApiException(ErrorCode.BODY_PROFILE_NOT_FOUND));
	}

	/** 등록·수정 (upsert). 팔길이 없으면 키 × 1.0 (P-07). */
	public Saved put(Long userId, Input in) {
		BigDecimal height = require(in.heightCm(), "키", 100, 250, "cm");
		BigDecimal weight = require(in.weightKg(), "몸무게", 20, 250, "kg");
		BigDecimal armSpan = optional(in.armSpanCm(), "팔길이", 100, 280, "cm");
		BigDecimal grip = optional(in.gripStrengthKg(), "악력", 0, 150, "kg");
		if (in.age() != null && (in.age() < 1 || in.age() > 120)) {
			throw new ApiException(ErrorCode.INVALID_BODY_PROFILE, "나이는 1~120 사이로 입력해 주세요.");
		}
		Gender gender = parseGender(in.gender());

		boolean estimated = armSpan == null;
		if (estimated) {
			armSpan = height;   // 키 × 1.0
		}
		User user = userService.getUser(userId);
		BodyProfile profile = bodyProfileRepository.findById(userId).orElseGet(() -> BodyProfile.create(userId));
		profile.replace(height, weight, armSpan, estimated, grip,
				in.age() == null ? null : in.age().shortValue(), gender);
		profile = bodyProfileRepository.saveAndFlush(profile);
		boolean completed = userService.onboardingStatus(user).completed();
		return new Saved(profile, completed);
	}

	// ---- T자 사진 (명세 303, 304) ----

	public record UploadUrl(String uploadUrl, String imageKey, Instant expiresAt) {
	}

	/** 303. 업로드 URL 발급 (10분). 서버는 파일을 받지 않는다. */
	@Transactional(readOnly = true)
	public UploadUrl tposeUploadUrl(Long userId, String contentType, Long sizeBytes) {
		String ext = IMAGE_EXT.get(contentType);
		if (ext == null) {
			throw new ApiException(ErrorCode.UNSUPPORTED_FILE_TYPE);
		}
		if (sizeBytes <= 0 || sizeBytes > TPOSE_MAX_BYTES) {
			throw new ApiException(ErrorCode.FILE_TOO_LARGE, "사진은 10MB 이하만 올릴 수 있습니다.");
		}
		get(userId);                                                          // 404 BODY_PROFILE_NOT_FOUND
		String key = "tpose/" + userId + "/" + UUID.randomUUID() + "." + ext;   // 키에 userId → 등록 때 소유자 확인
		String url = videoStorage.presignPut(key, contentType, TPOSE_URL_TTL)
				.orElseThrow(() -> new ApiException(ErrorCode.STORAGE_UNAVAILABLE));
		return new UploadUrl(url, key, Instant.now().plus(TPOSE_URL_TTL));
	}

	/** previousKey: 커밋 뒤 지울 이전 객체 (없으면 null) */
	public record TposeSaved(boolean replaced, Instant uploadedAt, String previousKey) {
	}

	/** 304. 등록. S3 에 실제로 있는지(크기·형식) 확인한 뒤에만 저장한다. 이전 객체 삭제는 커밋 뒤 호출자가 한다. */
	public TposeSaved registerTpose(Long userId, String imageKey) {
		if (!imageKey.startsWith("tpose/" + userId + "/")) {
			throw new ApiException(ErrorCode.FORBIDDEN);                       // 남의 경로
		}
		BodyProfile profile = get(userId);
		VideoStorage.ObjectMeta meta = videoStorage.head(imageKey)
				.orElseThrow(() -> new ApiException(ErrorCode.IMAGE_NOT_UPLOADED));
		boolean sizeOk = meta.sizeBytes() == VideoStorage.SIZE_UNKNOWN
				|| (meta.sizeBytes() > 0 && meta.sizeBytes() <= TPOSE_MAX_BYTES);
		boolean typeOk = meta.contentType() == null || IMAGE_EXT.containsKey(meta.contentType());
		if (!sizeOk || !typeOk) {
			throw new ApiException(ErrorCode.IMAGE_NOT_UPLOADED);
		}
		Instant now = Instant.now();
		String previous = profile.replaceTpose(imageKey, now);
		return new TposeSaved(previous != null, now, previous == null || previous.equals(imageKey) ? null : previous);
	}

	private static BigDecimal require(BigDecimal value, String label, int min, int max, String unit) {
		if (value == null) {
			throw new ApiException(ErrorCode.INVALID_BODY_PROFILE, label + "를 입력해 주세요.");
		}
		return optional(value, label, min, max, unit);
	}

	private static BigDecimal optional(BigDecimal value, String label, int min, int max, String unit) {
		if (value == null) {
			return null;
		}
		if (value.compareTo(BigDecimal.valueOf(min)) < 0 || value.compareTo(BigDecimal.valueOf(max)) > 0) {
			throw new ApiException(ErrorCode.INVALID_BODY_PROFILE,
					label + "는 " + min + "~" + max + unit + " 사이로 입력해 주세요.");
		}
		return value.setScale(1, RoundingMode.HALF_UP);
	}

	private static Gender parseGender(String raw) {
		if (raw == null) {
			return null;
		}
		try {
			return Gender.valueOf(raw);
		}
		catch (IllegalArgumentException e) {
			throw new ApiException(ErrorCode.INVALID_BODY_PROFILE, "성별은 MALE 또는 FEMALE 이어야 합니다.");
		}
	}
}
