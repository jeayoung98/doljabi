package com.doljabi.ai;

import lombok.Getter;

/** AI 호출 실패. errorCode 는 analysis_request.error_code 에 저장된다 (AI_TIMEOUT / AI_ERROR). */
@Getter
public class AiClientException extends RuntimeException {

	public static final String AI_TIMEOUT = "AI_TIMEOUT";
	public static final String AI_ERROR = "AI_ERROR";
	/** AI 는 200 을 줬지만 명세 601 판정 기준을 못 채운 경우 (Back 이 판정) */
	public static final String INVALID_AI_RESPONSE = "INVALID_AI_RESPONSE";

	private final String errorCode;

	public AiClientException(String errorCode, String message, Throwable cause) {
		super(message, cause);
		this.errorCode = errorCode;
	}

	public boolean isTimeout() {
		return AI_TIMEOUT.equals(errorCode);
	}
}
