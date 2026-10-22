package com.doljabi.ai;

/**
 * AI 서버(FastAPI) 분석 호출. 구현체는 둘:
 * - RestAiAnalyzeClient: 실제 HTTP 호출 (기본)
 * - MockAiAnalyzeClient: doljabi.ai.mock=true 일 때 (AI 서버 없이 로컬 테스트)
 */
public interface AiAnalyzeClient {

	/** 응답 본문 JSON 원문을 함께 돌려준다 (raw_response 보존용). */
	record Result(AiAnalyzeResponse response, String rawJson) {
	}

	/** @throws AiClientException 타임아웃(10초)·연결 실패·4xx/5xx */
	Result analyze(AiAnalyzeRequest request);
}
