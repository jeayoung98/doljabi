package com.doljabi.ai;

import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.stereotype.Component;
import tools.jackson.databind.json.JsonMapper;

import java.math.BigDecimal;
import java.math.RoundingMode;
import java.util.List;

/**
 * AI 서버 없이 쓰는 가짜 클라이언트 (doljabi.ai.mock=true, local 프로필).
 * 명세 601 응답 예시와 같은 모양을 돌려준다. stuckAtSec 은 분석 구간 끝에서 2.45초 전.
 */
@Component
@ConditionalOnProperty(name = "doljabi.ai.mock", havingValue = "true")
public class MockAiAnalyzeClient implements AiAnalyzeClient {

	private final JsonMapper json;

	public MockAiAnalyzeClient(JsonMapper json) {
		this.json = json;
	}

	@Override
	public Result analyze(AiAnalyzeRequest request) {
		BigDecimal stuckAt = request.window().endSec().subtract(new BigDecimal("2.45"))
				.max(request.window().startSec()).setScale(2, RoundingMode.HALF_UP);
		AiAnalyzeResponse response = new AiAnalyzeResponse(
				request.requestId(),
				stuckAt,
				"왼발을 한 칸 올리면 오른손이 다음 홀드에 닿습니다. (mock)",
				List.of(new AiAnalyzeResponse.Cause("REACH_SHORT", "리치 부족", new BigDecimal("0.58")),
						new AiAnalyzeResponse.Cause("FOOT_POSITION", "발 위치", new BigDecimal("0.31"))),
				json.readTree("{\"joints\":{\"L_ANKLE\":[0.33,0.74],\"R_WRIST\":[0.47,0.36]},\"sequence\":[\"LEFT_FOOT\",\"RIGHT_HAND\"]}"),
				json.readTree("{\"center\":[0.40,0.45],\"radius\":0.18}"));
		return new Result(response, json.writeValueAsString(response));
	}
}
