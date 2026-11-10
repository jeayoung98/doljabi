package com.doljabi.attempt;

import com.doljabi.analysis.AnalysisRequest;
import com.doljabi.analysis.AnalysisStatus;
import org.junit.jupiter.api.Test;

import java.math.BigDecimal;
import java.time.Instant;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** 분석 (재)요청 가능 조건 (명세 601 분석 요청 정책). */
class CanRequestAnalysisTest {

	private static Attempt attempt(Double marker) {
		return Attempt.create(1L, null, null, null, AttemptMode.POSE, AttemptSource.APP, AttemptResult.FAILED,
				Instant.now(), BigDecimal.valueOf(90), null, marker == null ? null : BigDecimal.valueOf(marker),
				marker == null ? MarkerSource.NONE : MarkerSource.AUTO);
	}

	private static Video video(boolean uploaded) {
		Video v = Video.pending(1L, 1L, "k", "video/mp4", 10L);
		if (uploaded) {
			v.markUploaded(10L, BigDecimal.valueOf(90), false, Instant.now());
		}
		return v;
	}

	private static AnalysisRequest analysis(AnalysisStatus status) {
		AnalysisRequest r = AnalysisRequest.processing(1L, 1L, BigDecimal.ZERO, BigDecimal.TEN, null, null, Instant.now());
		if (status == AnalysisStatus.COMPLETED) r.complete(Instant.now());
		if (status == AnalysisStatus.FAILED || status == AnalysisStatus.TIMEOUT) r.fail(status, "X", Instant.now());
		return r;
	}

	@Test
	void rules() {
		assertTrue(AttemptController.canRequestAnalysis(attempt(60.0), video(true), null));
		assertTrue(AttemptController.canRequestAnalysis(attempt(60.0), video(true), analysis(AnalysisStatus.TIMEOUT)));
		assertTrue(AttemptController.canRequestAnalysis(attempt(60.0), video(true), analysis(AnalysisStatus.FAILED)));
		assertFalse(AttemptController.canRequestAnalysis(attempt(null), video(true), null), "마킹 없음");
		assertFalse(AttemptController.canRequestAnalysis(attempt(60.0), video(false), null), "영상 미업로드");
		assertFalse(AttemptController.canRequestAnalysis(attempt(60.0), video(true), analysis(AnalysisStatus.PROCESSING)), "진행 중");
		assertFalse(AttemptController.canRequestAnalysis(attempt(60.0), video(true), analysis(AnalysisStatus.COMPLETED)), "이미 완료");
	}
}
