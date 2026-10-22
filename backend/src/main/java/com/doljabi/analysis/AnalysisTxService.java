package com.doljabi.analysis;

import com.doljabi.ai.AiAnalyzeRequest;
import com.doljabi.ai.AiAnalyzeResponse;
import com.doljabi.ai.AiClientException;
import com.doljabi.attempt.Attempt;
import com.doljabi.attempt.AttemptService;
import com.doljabi.attempt.Video;
import com.doljabi.attempt.VideoStatus;
import com.doljabi.bodyprofile.BodyProfile;
import com.doljabi.bodyprofile.BodyProfileRepository;
import com.doljabi.common.ApiException;
import com.doljabi.common.ErrorCode;
import lombok.RequiredArgsConstructor;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;

import java.math.BigDecimal;
import java.time.Duration;
import java.time.Instant;

/**
 * 분석 요청의 DB 작업만. 각 메서드가 하나의 트랜잭션이다.
 * AI 호출은 트랜잭션 밖(AnalysisService)에서 하므로, 요청 행을 먼저 커밋해 이력을 남기고 결과를 따로 커밋한다 (명세 601 처리 순서 10~12).
 */
@Service
@RequiredArgsConstructor
public class AnalysisTxService {

	static final BigDecimal WINDOW_SEC = BigDecimal.valueOf(20);          // REQ-25: 마킹 직전 20초
	static final Duration STALE_PROCESSING = Duration.ofSeconds(20);     // 서버 재시작 등으로 남은 PROCESSING
	static final int POSE_FRAMES_MAX_BYTES = 2 * 1024 * 1024;
	static final int HOLD_MAP_MAX_BYTES = 512 * 1024;

	private final AttemptService attemptService;
	private final AnalysisRequestRepository requestRepository;
	private final AnalysisResultRepository resultRepository;
	private final BodyProfileRepository bodyProfileRepository;
	private final JsonMapper json;

	public record Prepared(AnalysisRequest request, AiAnalyzeRequest payload) {
	}

	/** 처리 순서 2~10: 검증 후 PROCESSING 행 생성 + AI 에 보낼 입력 조립. */
	@Transactional
	public Prepared createProcessing(Long userId, Long attemptId, JsonNode poseFrames, JsonNode holdMap) {
		Attempt attempt = attemptService.getOwned(userId, attemptId);
		Video video = attemptService.getVideo(attemptId);
		if (attempt.getMarkerAtSec() == null) {
			throw new ApiException(ErrorCode.MARKER_NOT_FOUND);
		}
		if (video.getStatus() != VideoStatus.UPLOADED) {
			throw new ApiException(ErrorCode.VIDEO_NOT_READY);
		}
		requestRepository.findTopByAttemptIdOrderByRequestedAtDesc(attemptId).ifPresent(latest -> {
			if (latest.isInProgress()) {
				if (latest.getRequestedAt().plus(STALE_PROCESSING).isBefore(Instant.now())) {
					latest.fail(AnalysisStatus.TIMEOUT, AiClientException.AI_TIMEOUT, Instant.now());   // 분석 요청 정책
				}
				else {
					throw new ApiException(ErrorCode.ANALYSIS_IN_PROGRESS);
				}
			}
			else if (latest.getStatus() == AnalysisStatus.COMPLETED) {
				throw new ApiException(ErrorCode.ANALYSIS_ALREADY_COMPLETED);
			}
		});
		String poseJson = toJson(poseFrames, POSE_FRAMES_MAX_BYTES);
		String holdJson = toJson(holdMap, HOLD_MAP_MAX_BYTES);
		BodyProfile profile = bodyProfileRepository.findById(userId)
				.orElseThrow(() -> new ApiException(ErrorCode.BODY_PROFILE_NOT_FOUND));

		BigDecimal end = attempt.getMarkerAtSec();
		BigDecimal start = end.subtract(WINDOW_SEC).max(BigDecimal.ZERO);
		AnalysisRequest request = requestRepository.save(AnalysisRequest.processing(
				attemptId, userId, start, end, poseJson, holdJson, Instant.now()));

		AiAnalyzeRequest payload = new AiAnalyzeRequest(
				request.getRequestUuid(),
				new AiAnalyzeRequest.Video(video.getS3Key()),
				new AiAnalyzeRequest.Window(start, end),
				end, poseFrames, holdMap,
				new AiAnalyzeRequest.BodyProfile(profile.getHeightCm(), profile.getWeightKg(), profile.getArmSpanCm(),
						profile.getGripStrengthKg(), profile.getAge(),
						profile.getGender() == null ? null : profile.getGender().name(),
						profile.getSegmentLengths() == null ? null : json.readTree(profile.getSegmentLengths())));
		return new Prepared(request, payload);
	}

	/** 12-a: 결과 저장 + COMPLETED */
	@Transactional
	public AnalysisResult complete(Long requestId, AiAnalyzeResponse res, String rawJson) {
		AnalysisRequest request = requestRepository.findById(requestId).orElseThrow();
		AnalysisResult result = resultRepository.save(AnalysisResult.of(requestId, res.stuckAtSec(),
				json.writeValueAsString(res.causes()), json.writeValueAsString(res.recommendedPose()),
				res.reachRange() == null || res.reachRange().isNull() ? null : json.writeValueAsString(res.reachRange()),
				res.summary(), rawJson));
		request.complete(Instant.now());
		return result;
	}

	/** 12-b / 12-c: TIMEOUT 또는 FAILED */
	@Transactional
	public void fail(Long requestId, AnalysisStatus status, String errorCode) {
		requestRepository.findById(requestId).orElseThrow().fail(status, errorCode, Instant.now());
	}

	private String toJson(JsonNode node, int maxBytes) {
		if (node == null || node.isNull()) {
			return null;
		}
		String s = json.writeValueAsString(node);
		if (s.getBytes(java.nio.charset.StandardCharsets.UTF_8).length > maxBytes) {
			throw new ApiException(ErrorCode.INVALID_REQUEST);
		}
		return s;
	}
}
