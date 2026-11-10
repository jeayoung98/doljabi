package com.doljabi.attempt;

import com.doljabi.analysis.AnalysisRequest;
import com.doljabi.analysis.AnalysisRequestRepository;
import com.doljabi.analysis.AnalysisStatus;
import com.doljabi.auth.AuthUser;
import com.doljabi.auth.OnboardingRequired;
import com.doljabi.common.ApiException;
import com.doljabi.common.ApiResponse;
import com.doljabi.common.ErrorCode;
import com.doljabi.common.Times;
import com.doljabi.gym.GymColorGrade;
import com.doljabi.leaderboard.LeaderboardCache;
import jakarta.validation.Valid;
import jakarta.validation.constraints.NotNull;
import lombok.RequiredArgsConstructor;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.security.core.annotation.AuthenticationPrincipal;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PatchMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import java.math.BigDecimal;
import java.time.Instant;
import java.time.OffsetDateTime;

@RestController
@RequestMapping("/api/v1/attempts")
@RequiredArgsConstructor
@OnboardingRequired
public class AttemptController {

	private final AttemptService attemptService;
	private final VideoStorage videoStorage;
	private final AnalysisRequestRepository analysisRequestRepository;
	private final LeaderboardCache leaderboardCache;

	public record VideoMeta(String contentType, Long sizeBytes) {
	}

	public record CreateRequest(Long gymId, Long colorGradeId, Long problemId, AttemptMode mode, AttemptSource source,
			AttemptResult result, OffsetDateTime recordedAt, BigDecimal durationSec, BigDecimal toppedAtSec,
			BigDecimal markerAtSec, MarkerSource markerSource, @NotNull VideoMeta video) {
	}

	public record VideoUpload(Long videoId, VideoStatus status, String uploadUrl, String s3Key,
			OffsetDateTime uploadExpiresAt) {
	}

	public record CreateResponse(Long attemptId, AttemptResult result, boolean countsForLeaderboard, VideoUpload video) {
	}

	/** 501. 시도 기록 저장 (201). 영상 업로드 URL 은 커밋 뒤 발급하고, 실패하면 null 로 준다. */
	@PostMapping
	public ResponseEntity<ApiResponse<CreateResponse>> create(@AuthenticationPrincipal AuthUser auth,
			@Valid @RequestBody CreateRequest req) {
		AttemptService.Created created = attemptService.create(auth.userId(), new AttemptService.Input(
				req.gymId(), req.colorGradeId(), req.problemId(), req.mode(), req.source(), req.result(),
				req.recordedAt() == null ? null : req.recordedAt().toInstant(), req.durationSec(),
				req.toppedAtSec(), req.markerAtSec(), req.markerSource(),
				req.video().contentType(), req.video().sizeBytes()));
		Attempt a = created.attempt();
		Video v = created.video();
		VideoUpload upload = presign(v);
		if (a.countsForLeaderboard()) {                                   // 처리 순서 12: 커밋 뒤 캐시 무효화
			leaderboardCache.evict(a.getColorGrade().getVGrade());
		}
		return ResponseEntity.status(HttpStatus.CREATED).body(ApiResponse.created("시도가 기록되었습니다.",
				new CreateResponse(a.getId(), a.getResult(), a.countsForLeaderboard(), upload)));
	}

	public record ConfirmRequest(@NotNull BigDecimal durationSec, @NotNull Boolean watermarked) {
	}

	public record ConfirmResponse(Long attemptId, Long videoId, VideoStatus status, Long sizeBytes,
			boolean watermarked, OffsetDateTime uploadedAt) {
	}

	/** 502. 영상 업로드 완료 보고 */
	@PatchMapping("/{attemptId}/video")
	public ApiResponse<ConfirmResponse> confirmUpload(@AuthenticationPrincipal AuthUser auth,
			@PathVariable Long attemptId, @Valid @RequestBody ConfirmRequest req) {
		Video v = attemptService.confirmUpload(auth.userId(), attemptId, req.durationSec(), req.watermarked(), videoStorage);
		return ApiResponse.ok("영상 업로드가 확인되었습니다.", new ConfirmResponse(
				attemptId, v.getId(), v.getStatus(), v.getSizeBytes(), v.isWatermarked(), Times.kst(v.getUploadedAt())));
	}

	/** 503. 영상 업로드 URL 재발급 (PENDING 만). 발급 실패는 502 STORAGE_UNAVAILABLE. */
	@PostMapping("/{attemptId}/video/upload-url")
	public ApiResponse<VideoUpload> reissueUploadUrl(@AuthenticationPrincipal AuthUser auth, @PathVariable Long attemptId) {
		Video v = attemptService.getPendingVideo(auth.userId(), attemptId);
		VideoUpload upload = presign(v);
		if (upload.uploadUrl() == null) {
			throw new ApiException(ErrorCode.STORAGE_UNAVAILABLE);
		}
		return ApiResponse.ok("업로드 URL이 발급되었습니다.", upload);
	}

	public record GymRef(Long gymId, String name) {
	}

	public record ColorRef(Long colorGradeId, String colorName, String colorHex, int vGrade) {
	}

	public record ProblemRef(Long problemId, String name) {
	}

	public record VideoState(Long videoId, VideoStatus status, boolean watermarked, OffsetDateTime uploadedAt) {
	}

	public record LatestAnalysis(Long analysisId, AnalysisStatus status, OffsetDateTime requestedAt) {
	}

	public record DetailResponse(Long attemptId, GymRef gym, ColorRef color, ProblemRef problem, AttemptMode mode,
			AttemptSource source, AttemptResult result, OffsetDateTime recordedAt, BigDecimal durationSec,
			BigDecimal toppedAtSec, BigDecimal markerAtSec, MarkerSource markerSource, VideoState video,
			LatestAnalysis latestAnalysis, boolean canRequestAnalysis) {
	}

	/** 504. 시도 상세 조회. 연관 엔티티를 지연 로딩하므로 읽기 트랜잭션 안에서 조립한다. */
	@GetMapping("/{attemptId}")
	@Transactional(readOnly = true)
	public ApiResponse<DetailResponse> detail(@AuthenticationPrincipal AuthUser auth, @PathVariable Long attemptId) {
		Attempt a = attemptService.getOwned(auth.userId(), attemptId);
		Video v = attemptService.getVideo(attemptId);
		AnalysisRequest latest = analysisRequestRepository.findTopByAttemptIdOrderByRequestedAtDesc(attemptId).orElse(null);
		GymColorGrade c = a.getColorGrade();
		return ApiResponse.ok("조회에 성공했습니다.", new DetailResponse(
				a.getId(),
				new GymRef(a.getGym().getId(), a.getGym().getName()),
				new ColorRef(c.getId(), c.getColorName(), c.getColorHex(), c.getVGrade()),
				a.getProblem() == null ? null : new ProblemRef(a.getProblem().getId(), a.getProblem().getName()),
				a.getMode(), a.getSource(), a.getResult(), Times.kst(a.getRecordedAt()), a.getDurationSec(),
				a.getToppedAtSec(), a.getMarkerAtSec(), a.getMarkerSource(),
				new VideoState(v.getId(), v.getStatus(), v.isWatermarked(), Times.kst(v.getUploadedAt())),
				latest == null ? null : new LatestAnalysis(latest.getId(), latest.getStatus(), Times.kst(latest.getRequestedAt())),
				canRequestAnalysis(a, v, latest)));
	}

	/** 분석 요청 정책(명세 601): 마킹이 있고, 영상이 UPLOADED 이고, 최신 분석이 없거나 FAILED·TIMEOUT */
	static boolean canRequestAnalysis(Attempt a, Video v, AnalysisRequest latest) {
		return a.getMarkerAtSec() != null && v.getStatus() == VideoStatus.UPLOADED
				&& (latest == null || latest.getStatus() == AnalysisStatus.FAILED || latest.getStatus() == AnalysisStatus.TIMEOUT);
	}

	private VideoUpload presign(Video v) {
		String uploadUrl = videoStorage.presignPut(v.getS3Key(), v.getContentType()).orElse(null);
		OffsetDateTime expiresAt = uploadUrl == null ? null : Times.kst(Instant.now().plus(VideoStorage.UPLOAD_URL_TTL));
		return new VideoUpload(v.getId(), v.getStatus(), uploadUrl, v.getS3Key(), expiresAt);
	}
}
