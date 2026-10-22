package com.doljabi.ai;

import org.junit.jupiter.api.Test;
import tools.jackson.databind.json.JsonMapper;

import java.math.BigDecimal;
import java.util.UUID;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** mock 응답이 명세 601 의 판정 기준(COMPLETED 조건)을 만족하는지. */
class MockAiAnalyzeClientTest {

	@Test
	void mockResponse_matchesSpecShape() {
		JsonMapper json = JsonMapper.builder().build();
		UUID id = UUID.randomUUID();
		AiAnalyzeRequest req = new AiAnalyzeRequest(id, new AiAnalyzeRequest.Video("k"),
				new AiAnalyzeRequest.Window(new BigDecimal("41.35"), new BigDecimal("61.35")),
				new BigDecimal("61.35"), null, null, null);

		AiAnalyzeClient.Result r = new MockAiAnalyzeClient(json).analyze(req);

		assertEquals(id, r.response().requestId());
		assertEquals(new BigDecimal("58.90"), r.response().stuckAtSec());
		assertTrue(r.response().causes().size() >= 1 && r.response().causes().size() <= 2);
		assertTrue(r.rawJson().contains("REACH_SHORT"));
		// 원문 JSON 을 다시 읽어도 같은 객체가 된다 (RestAiAnalyzeClient 가 하는 역직렬화 경로 검증)
		assertEquals(r.response(), json.readValue(r.rawJson(), AiAnalyzeResponse.class));
	}
}
