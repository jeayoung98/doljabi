package com.doljabi.attempt;

import com.doljabi.common.ApiException;
import com.doljabi.common.ErrorCode;
import org.junit.jupiter.api.Test;

import java.math.BigDecimal;
import java.time.Duration;
import java.time.Instant;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/** 시각 관계 검증(명세 501) 만 검사한다. DB 는 필요 없다. */
class AttemptServiceTest {

	private static final Instant NOW = Instant.parse("2026-10-20T10:12:05Z");

	private static AttemptService.Input input(AttemptResult result, Double topped, Double marker, MarkerSource ms,
			AttemptSource source, Instant recordedAt) {
		return new AttemptService.Input(1L, 1L, null, AttemptMode.POSE, source, result, recordedAt,
				BigDecimal.valueOf(94.2), topped == null ? null : BigDecimal.valueOf(topped),
				marker == null ? null : BigDecimal.valueOf(marker), ms, "video/mp4", 1000L);
	}

	private static void assertTimingError(AttemptService.Input in) {
		ApiException e = assertThrows(ApiException.class, () -> AttemptService.validateTiming(in, NOW));
		assertEquals(ErrorCode.INVALID_ATTEMPT_TIMING, e.getCode());
	}

	@Test
	void validCases() {
		assertDoesNotThrow(() -> AttemptService.validateTiming(
				input(AttemptResult.FAILED, null, 61.35, MarkerSource.AUTO, AttemptSource.APP, NOW), NOW));
		assertDoesNotThrow(() -> AttemptService.validateTiming(
				input(AttemptResult.TOPPED, 80.0, null, MarkerSource.NONE, AttemptSource.APP, NOW), NOW));
		assertDoesNotThrow(() -> AttemptService.validateTiming(
				input(AttemptResult.FAILED, null, 30.0, MarkerSource.MANUAL, AttemptSource.UPLOAD, NOW), NOW));
	}

	@Test
	void invalidCases() {
		// 완등인데 탑 시각 없음
		assertTimingError(input(AttemptResult.TOPPED, null, null, MarkerSource.NONE, AttemptSource.APP, NOW));
		// 탑 시각이 녹화 길이보다 큼
		assertTimingError(input(AttemptResult.TOPPED, 100.0, null, MarkerSource.NONE, AttemptSource.APP, NOW));
		// 마킹 값이 있는데 NONE
		assertTimingError(input(AttemptResult.FAILED, null, 10.0, MarkerSource.NONE, AttemptSource.APP, NOW));
		// 마킹 없는데 AUTO
		assertTimingError(input(AttemptResult.FAILED, null, null, MarkerSource.AUTO, AttemptSource.APP, NOW));
		// MANUAL 은 UPLOAD 만
		assertTimingError(input(AttemptResult.FAILED, null, 10.0, MarkerSource.MANUAL, AttemptSource.APP, NOW));
		// 녹화 시작이 미래 (5분 허용 초과)
		assertTimingError(input(AttemptResult.FAILED, null, null, MarkerSource.NONE, AttemptSource.APP,
				NOW.plus(Duration.ofMinutes(6))));
	}
}
