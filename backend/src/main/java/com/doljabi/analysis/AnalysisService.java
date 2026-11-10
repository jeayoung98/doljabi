package com.doljabi.analysis;

import com.doljabi.ai.AiAnalyzeClient;
import com.doljabi.ai.AiAnalyzeRequest;
import com.doljabi.ai.AiAnalyzeResponse;
import com.doljabi.ai.AiClientException;
import com.doljabi.attempt.AttemptService;
import com.doljabi.common.ApiException;
import com.doljabi.common.ErrorCode;
import com.doljabi.common.Times;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;

import java.math.BigDecimal;
import java.time.OffsetDateTime;

/**
 * 다음 자세 분석 (명세 601·602). 흐름: 요청 행 커밋 → AI 동기 호출(10초) → 결과 커밋.
 * 이 클래스는 트랜잭션이 없다. DB 작업은 AnalysisTxService 가 단계별로 커밋한다.
 */
@Slf4j
@Service
@RequiredArgsConstructor
public class AnalysisService {

	private final AnalysisTxService tx;
	private final AiAnalyzeClient aiClient;
	private final AttemptService attemptService;
	private final AnalysisRequestRepository requestRepository;
	private final AnalysisResultRepository resultRepository;
	private final JsonMapper json;

	public record Window(BigDecimal startSec, BigDecimal endSec) {
	}

	public record ResultView(BigDecimal stuckAtSec, String summary, JsonNode causes, JsonNode recommendedPose,
			JsonNode reachRange) {
	}

	public record View(Long analysisId, Long attemptId, AnalysisStatus status, Window window, ResultView result,
			String errorCode, OffsetDateTime requestedAt, OffsetDateTime completedAt) {
	}

	/** 601. 분석 요청. 성공이면 COMPLETED 뷰, 실패면 502/504 를 던지고 상태는 DB 에 남긴다. */
	public View request(Long userId, Long attemptId, JsonNode poseFrames, JsonNode holdMap) {
		AnalysisTxService.Prepared prepared = tx.createProcessing(userId, attemptId, poseFrames, holdMap);
		AnalysisRequest req = prepared.request();
		AiAnalyzeRequest payload = prepared.payload();

		AiAnalyzeClient.Result aiResult;
		try {
			aiResult = aiClient.analyze(payload);
		}
		catch (AiClientException e) {
			log.warn("AI 호출 실패 attempt={} request={} code={}", attemptId, req.getRequestUuid(), e.getErrorCode(), e);
			tx.fail(req.getId(), e.isTimeout() ? AnalysisStatus.TIMEOUT : AnalysisStatus.FAILED, e.getErrorCode());
			throw new ApiException(e.isTimeout() ? ErrorCode.ANALYSIS_TIMEOUT : ErrorCode.ANALYSIS_FAILED);
		}
		String invalid = validate(aiResult.response(), payload);
		if (invalid != null) {
			log.warn("AI 응답 검증 실패 attempt={} reason={}", attemptId, invalid);
			tx.fail(req.getId(), AnalysisStatus.FAILED, AiClientException.INVALID_AI_RESPONSE);
			throw new ApiException(ErrorCode.ANALYSIS_FAILED);
		}
		AnalysisResult result = tx.complete(req.getId(), aiResult.response(), aiResult.rawJson());
		return view(requestRepository.findById(req.getId()).orElseThrow(), result);
	}

	/** 602. 최신 분석 1건 (AI 호출 없음). */
	@Transactional(readOnly = true)
	public View latest(Long userId, Long attemptId) {
		attemptService.getOwned(userId, attemptId);
		AnalysisRequest req = requestRepository.findTopByAttemptIdOrderByRequestedAtDesc(attemptId)
				.orElseThrow(() -> new ApiException(ErrorCode.ANALYSIS_NOT_FOUND));
		AnalysisResult result = req.getStatus() == AnalysisStatus.COMPLETED
				? resultRepository.findById(req.getId()).orElse(null) : null;
		return view(req, result);
	}

	/** 명세 601 판정 기준: COMPLETED 조건을 못 채우면 사유 문자열, 괜찮으면 null */
	static String validate(AiAnalyzeResponse res, AiAnalyzeRequest payload) {
		if (res == null) return "empty";
		if (!payload.requestId().equals(res.requestId())) return "requestId mismatch";
		if (res.causes() == null || res.causes().isEmpty() || res.causes().size() > 2) return "causes must be 1~2";
		if (res.summary() == null || res.summary().isBlank() || res.summary().length() > 200) return "summary";
		if (res.recommendedPose() == null || res.recommendedPose().isNull()) return "recommendedPose";
		BigDecimal s = res.stuckAtSec();
		if (s == null || s.compareTo(payload.window().startSec()) < 0 || s.compareTo(payload.window().endSec()) > 0) {
			return "stuckAtSec out of window";
		}
		return null;
	}

	private View view(AnalysisRequest req, AnalysisResult result) {
		ResultView rv = result == null ? null : new ResultView(result.getStuckAtSec(), result.getSummary(),
				json.readTree(result.getCauses()), json.readTree(result.getRecommendedPose()),
				result.getReachRange() == null ? null : json.readTree(result.getReachRange()));
		return new View(req.getId(), req.getAttemptId(), req.getStatus(),
				new Window(req.getWindowStartSec(), req.getWindowEndSec()), rv, req.getErrorCode(),
				Times.kst(req.getRequestedAt()), Times.kst(req.getCompletedAt()));
	}
}
