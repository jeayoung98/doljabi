package com.doljabi.common;

/** 성공 응답 봉투. 공통 명세: { statusCode, message, data } (data 없으면 null). */
public record ApiResponse<T>(int statusCode, String message, T data) {

	public static <T> ApiResponse<T> ok(String message, T data) {
		return new ApiResponse<>(200, message, data);
	}

	public static <T> ApiResponse<T> created(String message, T data) {
		return new ApiResponse<>(201, message, data);
	}
}
