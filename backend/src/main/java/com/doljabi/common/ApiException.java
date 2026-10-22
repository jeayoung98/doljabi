package com.doljabi.common;

import lombok.Getter;

/** 서비스에서 던지면 GlobalExceptionHandler 가 명세 형식의 오류 응답으로 바꾼다. */
@Getter
public class ApiException extends RuntimeException {

	private final ErrorCode code;

	public ApiException(ErrorCode code) {
		this(code, code.getMessage());
	}

	public ApiException(ErrorCode code, String message) {
		super(message);
		this.code = code;
	}
}
