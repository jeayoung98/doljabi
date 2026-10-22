package com.doljabi.record;

import com.doljabi.analysis.AnalysisRequestRepository;
import com.doljabi.analysis.AnalysisStatus;
import com.doljabi.attempt.Attempt;
import com.doljabi.attempt.AttemptRepository;
import com.doljabi.common.ApiException;
import com.doljabi.common.ErrorCode;
import com.doljabi.common.PageResponse;
import com.doljabi.common.Times;
import com.doljabi.gym.Gym;
import com.doljabi.gym.GymColorGradeRepository;
import com.doljabi.gym.GymRepository;
import lombok.RequiredArgsConstructor;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.PageRequest;
import org.springframework.data.domain.Sort;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.time.Instant;
import java.time.LocalDate;
import java.time.temporal.ChronoUnit;
import java.util.List;
import java.util.Map;
import java.util.function.Function;
import java.util.stream.Collectors;

/** 기록 탭 (명세 701~703). 리더보드와 달리 모드·출처 구분 없이 있는 그대로 센다. */
@Service
@RequiredArgsConstructor
@Transactional(readOnly = true)
public class RecordService {

	static final long MAX_RANGE_DAYS = 366;

	private final AttemptRepository attemptRepository;
	private final AnalysisRequestRepository analysisRequestRepository;
	private final GymRepository gymRepository;
	private final GymColorGradeRepository colorGradeRepository;

	/** 701 */
	public List<GymRecordStat> gyms(Long userId) {
		return attemptRepository.gymStats(userId);
	}

	public record ColorStat(Long colorGradeId, String colorName, String colorHex, int vGrade, long attemptCount,
			long toppedCount) {
	}

	public record AttemptSummary(Attempt attempt, AnalysisStatus analysisStatus) {
	}

	public record GymDetail(Gym gym, List<ColorStat> colorStats, PageResponse<AttemptSummary> attempts) {
	}

	/** 702. 비활성 암장도 허용. 시도가 없는 색은 0. */
	public GymDetail gymDetail(Long userId, Long gymId, Long colorGradeId, int page, int size) {
		validatePage(page, size);
		Gym gym = gymRepository.findById(gymId).orElseThrow(() -> new ApiException(ErrorCode.GYM_NOT_FOUND));
		if (colorGradeId != null) {
			colorGradeRepository.findByIdAndGymId(colorGradeId, gymId)
					.orElseThrow(() -> new ApiException(ErrorCode.COLOR_NOT_IN_GYM));
		}
		Map<Long, ColorRecordStat> stats = attemptRepository.colorStats(userId, gymId).stream()
				.collect(Collectors.toMap(ColorRecordStat::colorGradeId, Function.identity()));
		List<ColorStat> colorStats = colorGradeRepository.findAllByGymIdOrderBySortOrder(gymId).stream()
				.map(c -> {
					ColorRecordStat s = stats.get(c.getId());
					return new ColorStat(c.getId(), c.getColorName(), c.getColorHex(), c.getVGrade(),
							s == null ? 0 : s.attemptCount(), s == null ? 0 : s.toppedCount());
				})
				.toList();
		PageRequest pageable = PageRequest.of(page, size, Sort.by(Sort.Direction.DESC, "recordedAt"));
		Page<Attempt> attempts = colorGradeId == null
				? attemptRepository.findByUserIdAndGymId(userId, gymId, pageable)
				: attemptRepository.findByUserIdAndGymIdAndColorGradeId(userId, gymId, colorGradeId, pageable);
		return new GymDetail(gym, colorStats, withAnalysis(attempts));
	}

	/** 703. from·to 는 KST 날짜(포함). 둘 다 없으면 전체. */
	public PageResponse<AttemptSummary> byDate(Long userId, LocalDate from, LocalDate to, int page, int size) {
		validatePage(page, size);
		if (from != null && to != null && (to.isBefore(from) || ChronoUnit.DAYS.between(from, to) > MAX_RANGE_DAYS)) {
			throw new ApiException(ErrorCode.INVALID_DATE_RANGE);
		}
		Instant start = from == null ? Instant.EPOCH : from.atStartOfDay(Times.KST).toInstant();
		Instant end = to == null ? Instant.now().plus(1, ChronoUnit.DAYS) : to.plusDays(1).atStartOfDay(Times.KST).toInstant();
		PageRequest pageable = PageRequest.of(page, size, Sort.by(Sort.Direction.DESC, "recordedAt"));
		return withAnalysis(attemptRepository.findByUserIdAndRecordedAtGreaterThanEqualAndRecordedAtLessThan(
				userId, start, end, pageable));
	}

	private PageResponse<AttemptSummary> withAnalysis(Page<Attempt> page) {
		Map<Long, AnalysisStatus> latest = analysisRequestRepository.latestStatusByAttemptIds(
				page.getContent().stream().map(Attempt::getId).toList());
		List<AttemptSummary> content = page.getContent().stream()
				.map(a -> new AttemptSummary(a, latest.get(a.getId())))
				.toList();
		return new PageResponse<>(content, page.getNumber(), page.getSize(), page.getTotalElements(), page.hasNext());
	}

	private static void validatePage(int page, int size) {
		if (page < 0 || size < 1 || size > PageResponse.MAX_SIZE) {
			throw new ApiException(ErrorCode.INVALID_REQUEST);
		}
	}
}
