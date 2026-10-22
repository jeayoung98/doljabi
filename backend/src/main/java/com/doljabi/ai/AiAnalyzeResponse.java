package com.doljabi.ai;

import tools.jackson.databind.JsonNode;

import java.math.BigDecimal;
import java.util.List;
import java.util.UUID;

/** AI → Back 출력 (명세 601 "AI 처리 명세", 임시안). 원문은 analysis_result.raw_response 에 따로 보존한다. */
public record AiAnalyzeResponse(UUID requestId, BigDecimal stuckAtSec, String summary, List<Cause> causes,
		JsonNode recommendedPose, JsonNode reachRange) {

	public record Cause(String code, String label, BigDecimal confidence) {
	}
}
