package com.doljabi.analysis;

import com.doljabi.ai.AiAnalyzeRequest;
import com.doljabi.ai.AiAnalyzeResponse;
import org.junit.jupiter.api.Test;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;

import java.math.BigDecimal;
import java.util.List;
import java.util.UUID;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;

/** AI 응답 검증(명세 601 판정 기준). DB·AI 없이 돈다. */
class AnalysisServiceTest {

	private static final JsonMapper JSON = JsonMapper.builder().build();
	private static final UUID ID = UUID.randomUUID();
	private static final AiAnalyzeRequest PAYLOAD = new AiAnalyzeRequest(ID, new AiAnalyzeRequest.Video("k"),
			new AiAnalyzeRequest.Window(new BigDecimal("41.35"), new BigDecimal("61.35")),
			new BigDecimal("61.35"), null, null, null);
	private static final JsonNode POSE = JSON.readTree("{\"joints\":{}}");
	private static final List<AiAnalyzeResponse.Cause> ONE_CAUSE =
			List.of(new AiAnalyzeResponse.Cause("REACH_SHORT", "리치 부족", new BigDecimal("0.5")));

	private static AiAnalyzeResponse res(UUID id, String stuck, String summary, List<AiAnalyzeResponse.Cause> causes,
			JsonNode pose) {
		return new AiAnalyzeResponse(id, stuck == null ? null : new BigDecimal(stuck), summary, causes, pose, null);
	}

	@Test
	void valid() {
		assertNull(AnalysisService.validate(res(ID, "58.90", "왼발을 올리세요", ONE_CAUSE, POSE), PAYLOAD));
	}

	@Test
	void invalid() {
		assertEquals("requestId mismatch", AnalysisService.validate(res(UUID.randomUUID(), "58.90", "s", ONE_CAUSE, POSE), PAYLOAD));
		assertEquals("causes must be 1~2", AnalysisService.validate(res(ID, "58.90", "s", List.of(), POSE), PAYLOAD));
		assertEquals("summary", AnalysisService.validate(res(ID, "58.90", " ", ONE_CAUSE, POSE), PAYLOAD));
		assertEquals("recommendedPose", AnalysisService.validate(res(ID, "58.90", "s", ONE_CAUSE, null), PAYLOAD));
		assertEquals("stuckAtSec out of window", AnalysisService.validate(res(ID, "70.00", "s", ONE_CAUSE, POSE), PAYLOAD));
		assertEquals("stuckAtSec out of window", AnalysisService.validate(res(ID, null, "s", ONE_CAUSE, POSE), PAYLOAD));
	}
}
