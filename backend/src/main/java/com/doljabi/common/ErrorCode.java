package com.doljabi.common;

import lombok.Getter;
import lombok.RequiredArgsConstructor;
import org.springframework.http.HttpStatus;

/** API 명세의 오류 코드 전부. enum 이름이 응답의 error.code 가 된다. */
@Getter
@RequiredArgsConstructor
public enum ErrorCode {
	// 공통
	INVALID_REQUEST(HttpStatus.BAD_REQUEST, "요청 값이 올바르지 않습니다."),
	UNAUTHORIZED(HttpStatus.UNAUTHORIZED, "로그인이 필요합니다."),
	TOKEN_EXPIRED(HttpStatus.UNAUTHORIZED, "로그인이 만료되었습니다."),
	ONBOARDING_REQUIRED(HttpStatus.FORBIDDEN, "온보딩을 먼저 완료해 주세요."),
	FORBIDDEN(HttpStatus.FORBIDDEN, "접근할 수 없습니다."),
	NOT_FOUND(HttpStatus.NOT_FOUND, "요청한 자원을 찾을 수 없습니다."),
	INTERNAL_ERROR(HttpStatus.INTERNAL_SERVER_ERROR, "서버 오류가 발생했습니다."),
	// 계정
	INVALID_GOOGLE_TOKEN(HttpStatus.UNAUTHORIZED, "Google 인증에 실패했습니다. 다시 시도해 주세요."),
	GOOGLE_UNAVAILABLE(HttpStatus.BAD_GATEWAY, "잠시 후 다시 시도해 주세요."),
	INVALID_REFRESH_TOKEN(HttpStatus.UNAUTHORIZED, "다시 로그인해 주세요."),
	// 회원
	NICKNAME_DUPLICATED(HttpStatus.CONFLICT, "이미 사용 중인 닉네임입니다."),
	INVALID_NICKNAME(HttpStatus.UNPROCESSABLE_CONTENT, "닉네임은 2~12자의 한글, 영문, 숫자, 밑줄만 쓸 수 있습니다."),
	CONSENT_REQUIRED(HttpStatus.UNPROCESSABLE_CONTENT, "필수 동의 항목에 모두 동의해야 합니다."),
	// 신체 프로필
	BODY_PROFILE_NOT_FOUND(HttpStatus.NOT_FOUND, "신체 정보를 먼저 입력해 주세요."),
	INVALID_BODY_PROFILE(HttpStatus.UNPROCESSABLE_CONTENT, "신체 정보가 올바르지 않습니다."),
	// 암장
	INVALID_COORDINATE(HttpStatus.UNPROCESSABLE_CONTENT, "위치 정보가 올바르지 않습니다."),
	GYM_NOT_FOUND(HttpStatus.NOT_FOUND, "암장을 찾을 수 없습니다."),
	COLOR_NOT_IN_GYM(HttpStatus.UNPROCESSABLE_CONTENT, "이 암장의 색이 아닙니다."),
	PROBLEM_NOT_FOUND(HttpStatus.NOT_FOUND, "문제를 찾을 수 없습니다."),
	ROUTE_ANSWER_NOT_FOUND(HttpStatus.NOT_FOUND, "이 문제는 정답지가 없어요."),
	// 시도
	PROBLEM_MISMATCH(HttpStatus.UNPROCESSABLE_CONTENT, "선택한 문제가 암장·색과 맞지 않습니다."),
	INVALID_ATTEMPT_TIMING(HttpStatus.UNPROCESSABLE_CONTENT, "녹화 시간 정보가 올바르지 않습니다."),
	UPLOAD_TOO_LONG(HttpStatus.UNPROCESSABLE_CONTENT, "업로드 영상은 3분 이하만 분석할 수 있습니다."),
	FILE_TOO_LARGE(HttpStatus.UNPROCESSABLE_CONTENT, "영상은 2GB 이하만 올릴 수 있습니다."),
	ATTEMPT_NOT_FOUND(HttpStatus.NOT_FOUND, "시도 기록을 찾을 수 없습니다."),
	WATERMARK_NOT_ALLOWED(HttpStatus.UNPROCESSABLE_CONTENT, "성공 워터마크는 완등 영상에만 넣을 수 있습니다."),
	VIDEO_NOT_UPLOADED(HttpStatus.UNPROCESSABLE_CONTENT, "영상 업로드가 끝나지 않았습니다."),
	UNSUPPORTED_FILE_TYPE(HttpStatus.UNPROCESSABLE_CONTENT, "JPG 또는 PNG 사진만 올릴 수 있습니다."),
	IMAGE_NOT_UPLOADED(HttpStatus.UNPROCESSABLE_CONTENT, "사진 업로드가 끝나지 않았습니다. 다시 올려 주세요."),
	VIDEO_ALREADY_UPLOADED(HttpStatus.CONFLICT, "이미 업로드된 영상입니다."),
	STORAGE_UNAVAILABLE(HttpStatus.BAD_GATEWAY, "저장소에 연결할 수 없습니다. 잠시 후 다시 시도해 주세요."),
	// 분석
	MARKER_NOT_FOUND(HttpStatus.UNPROCESSABLE_CONTENT, "분석할 구간을 찾지 못했습니다."),
	VIDEO_NOT_READY(HttpStatus.CONFLICT, "영상을 올리는 중입니다. 잠시 후 다시 시도해 주세요."),
	ANALYSIS_IN_PROGRESS(HttpStatus.CONFLICT, "분석이 진행 중입니다."),
	ANALYSIS_ALREADY_COMPLETED(HttpStatus.CONFLICT, "이미 분석이 완료된 시도입니다."),
	ANALYSIS_NOT_FOUND(HttpStatus.NOT_FOUND, "분석 기록이 없습니다."),
	ANALYSIS_FAILED(HttpStatus.BAD_GATEWAY, "죄송합니다. 분석할 수 없습니다. 기록에서 다시 요청해 주세요."),
	ANALYSIS_TIMEOUT(HttpStatus.GATEWAY_TIMEOUT, "죄송합니다. 분석할 수 없습니다. 기록에서 다시 요청해 주세요."),
	// 기록
	INVALID_DATE_RANGE(HttpStatus.UNPROCESSABLE_CONTENT, "조회 기간이 올바르지 않습니다.");

	private final HttpStatus status;
	private final String message;
}
