package com.doljabi.ai;

import com.doljabi.config.DoljabiProperties;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.http.MediaType;
import org.springframework.http.client.SimpleClientHttpRequestFactory;
import org.springframework.stereotype.Component;
import org.springframework.web.client.ResourceAccessException;
import org.springframework.web.client.RestClient;
import org.springframework.web.client.RestClientResponseException;
import tools.jackson.databind.json.JsonMapper;

import java.net.SocketTimeoutException;
import java.time.Duration;

/** 실제 AI 서버 호출. POST {AI_SERVER_URL}/internal/v1/analyze, 연결+응답 합쳐 10초 제한 (P-17). */
@Component
@ConditionalOnProperty(name = "doljabi.ai.mock", havingValue = "false", matchIfMissing = true)
public class RestAiAnalyzeClient implements AiAnalyzeClient {

	static final Duration TIMEOUT = Duration.ofSeconds(10);

	private final RestClient restClient;
	private final JsonMapper json;

	public RestAiAnalyzeClient(DoljabiProperties props, JsonMapper json) {
		SimpleClientHttpRequestFactory factory = new SimpleClientHttpRequestFactory();
		factory.setConnectTimeout(3000);
		factory.setReadTimeout((int) TIMEOUT.toMillis());
		this.restClient = RestClient.builder().baseUrl(props.ai().baseUrl()).requestFactory(factory).build();
		this.json = json;
	}

	@Override
	public Result analyze(AiAnalyzeRequest request) {
		String raw;
		try {
			raw = restClient.post().uri("/internal/v1/analyze")
					.contentType(MediaType.APPLICATION_JSON)
					.body(request)
					.retrieve()
					.body(String.class);
		}
		catch (ResourceAccessException e) {   // 연결 실패·읽기 타임아웃
			boolean timeout = e.getCause() instanceof SocketTimeoutException;
			throw new AiClientException(timeout ? AiClientException.AI_TIMEOUT : AiClientException.AI_ERROR,
					e.getMessage(), e);
		}
		catch (RestClientResponseException e) {   // 4xx·5xx
			throw new AiClientException(AiClientException.AI_ERROR, "AI 응답 " + e.getStatusCode(), e);
		}
		if (raw == null || raw.isBlank()) {
			throw new AiClientException(AiClientException.AI_ERROR, "AI 응답 본문 없음", null);
		}
		return new Result(json.readValue(raw, AiAnalyzeResponse.class), raw);
	}
}
