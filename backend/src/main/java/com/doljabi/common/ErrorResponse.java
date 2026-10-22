package com.doljabi.common;

/** 실패 응답 봉투. 공통 명세: { statusCode, message, error: { code } }. */
public record ErrorResponse(int statusCode, String message, Error error) {

	public record Error(String code) {
	}

	public static ErrorResponse of(ErrorCode code) {
		return of(code, code.getMessage());
	}

	public static ErrorResponse of(ErrorCode code, String message) {
		return new ErrorResponse(code.getStatus().value(), message, new Error(code.name()));
	}
}
