package com.doljabi.ai;

import tools.jackson.databind.JsonNode;

import java.math.BigDecimal;
import java.util.UUID;

/** Back → AI POST /internal/v1/analyze 입력 (명세 601 "AI 처리 명세", 임시안). */
public record AiAnalyzeRequest(UUID requestId, Video video, Window window, BigDecimal markerAtSec,
		JsonNode poseFrames, JsonNode holdMap, BodyProfile bodyProfile) {

	public record Video(String s3Key) {
	}

	public record Window(BigDecimal startSec, BigDecimal endSec) {
	}

	public record BodyProfile(BigDecimal heightCm, BigDecimal weightKg, BigDecimal armSpanCm, BigDecimal gripStrengthKg,
			Short age, String gender, JsonNode segmentLengths) {
	}
}
