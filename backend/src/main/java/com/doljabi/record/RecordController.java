package com.doljabi.record;

import com.doljabi.analysis.AnalysisStatus;
import com.doljabi.attempt.Attempt;
import com.doljabi.attempt.AttemptMode;
import com.doljabi.attempt.AttemptResult;
import com.doljabi.attempt.AttemptSource;
import com.doljabi.auth.AuthUser;
import com.doljabi.auth.OnboardingRequired;
import com.doljabi.common.ApiResponse;
import com.doljabi.common.PageResponse;
import com.doljabi.common.Times;
import com.doljabi.gym.GymColorGrade;
import lombok.RequiredArgsConstructor;
import org.springframework.format.annotation.DateTimeFormat;
import org.springframework.security.core.annotation.AuthenticationPrincipal;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

import java.math.BigDecimal;
import java.time.LocalDate;
import java.time.OffsetDateTime;
import java.util.List;

@RestController
@RequestMapping("/api/v1/records")
@RequiredArgsConstructor
@OnboardingRequired
public class RecordController {

	private final RecordService recordService;

	public record GymItem(Long gymId, String name, long attemptCount, long toppedCount, OffsetDateTime lastVisitedAt) {
	}

	public record GymsResponse(List<GymItem> gyms) {
	}

	/** 701. 암장별 기록 목록 */
	@GetMapping("/gyms")
	public ApiResponse<GymsResponse> gyms(@AuthenticationPrincipal AuthUser auth) {
		List<GymItem> gyms = recordService.gyms(auth.userId()).stream()
				.map(s -> new GymItem(s.gymId(), s.name(), s.attemptCount(), s.toppedCount(), Times.kst(s.lastVisitedAt())))
				.toList();
		return ApiResponse.ok("조회에 성공했습니다.", new GymsResponse(gyms));
	}

	public record GymRef(Long gymId, String name) {
	}

	public record ColorRef(Long colorGradeId, String colorName, String colorHex, int vGrade) {
	}

	/** 702 시도 목록 항목 (색은 평평하게) */
	public record GymAttemptItem(Long attemptId, OffsetDateTime recordedAt, Long colorGradeId, String colorName,
			String colorHex, int vGrade, AttemptMode mode, AttemptSource source, AttemptResult result,
			BigDecimal durationSec, AnalysisStatus analysisStatus) {
	}

	public record GymDetailResponse(GymRef gym, List<RecordService.ColorStat> colorStats,
			PageResponse<GymAttemptItem> attempts) {
	}

	/** 702. 암장 상세 기록 (색깔별 완등 수 · 시도 목록) */
	@GetMapping("/gyms/{gymId}")
	public ApiResponse<GymDetailResponse> gymDetail(@AuthenticationPrincipal AuthUser auth, @PathVariable Long gymId,
			@RequestParam(required = false) Long colorGradeId,
			@RequestParam(defaultValue = "0") int page,
			@RequestParam(defaultValue = "" + PageResponse.DEFAULT_SIZE) int size) {
		RecordService.GymDetail d = recordService.gymDetail(auth.userId(), gymId, colorGradeId, page, size);
		PageResponse<RecordService.AttemptSummary> p = d.attempts();
		List<GymAttemptItem> items = p.content().stream().map(s -> {
			Attempt a = s.attempt();
			GymColorGrade c = a.getColorGrade();
			return new GymAttemptItem(a.getId(), Times.kst(a.getRecordedAt()), c.getId(), c.getColorName(),
					c.getColorHex(), c.getVGrade(), a.getMode(), a.getSource(), a.getResult(), a.getDurationSec(),
					s.analysisStatus());
		}).toList();
		return ApiResponse.ok("조회에 성공했습니다.", new GymDetailResponse(
				new GymRef(d.gym().getId(), d.gym().getName()), d.colorStats(),
				new PageResponse<>(items, p.page(), p.size(), p.totalElements(), p.hasNext())));
	}

	/** 703 항목 (암장·색은 객체로) */
	public record DateAttemptItem(Long attemptId, LocalDate recordedDate, OffsetDateTime recordedAt, GymRef gym,
			ColorRef color, AttemptMode mode, AttemptSource source, AttemptResult result, BigDecimal durationSec,
			AnalysisStatus analysisStatus) {
	}

	/** 703. 날짜별 기록 조회 */
	@GetMapping("/attempts")
	public ApiResponse<PageResponse<DateAttemptItem>> byDate(@AuthenticationPrincipal AuthUser auth,
			@RequestParam(required = false) @DateTimeFormat(iso = DateTimeFormat.ISO.DATE) LocalDate from,
			@RequestParam(required = false) @DateTimeFormat(iso = DateTimeFormat.ISO.DATE) LocalDate to,
			@RequestParam(defaultValue = "0") int page,
			@RequestParam(defaultValue = "" + PageResponse.DEFAULT_SIZE) int size) {
		PageResponse<RecordService.AttemptSummary> p = recordService.byDate(auth.userId(), from, to, page, size);
		List<DateAttemptItem> items = p.content().stream().map(s -> {
			Attempt a = s.attempt();
			GymColorGrade c = a.getColorGrade();
			OffsetDateTime at = Times.kst(a.getRecordedAt());
			return new DateAttemptItem(a.getId(), at.toLocalDate(), at,
					new GymRef(a.getGym().getId(), a.getGym().getName()),
					new ColorRef(c.getId(), c.getColorName(), c.getColorHex(), c.getVGrade()),
					a.getMode(), a.getSource(), a.getResult(), a.getDurationSec(), s.analysisStatus());
		}).toList();
		return ApiResponse.ok("조회에 성공했습니다.", new PageResponse<>(items, p.page(), p.size(), p.totalElements(), p.hasNext()));
	}
}
