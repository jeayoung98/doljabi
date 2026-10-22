package com.doljabi.analysis;

import org.springframework.data.jpa.repository.JpaRepository;

import java.util.Collection;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.function.BinaryOperator;
import java.util.stream.Collectors;

public interface AnalysisRequestRepository extends JpaRepository<AnalysisRequest, Long> {

	/** 시도의 최신 분석 요청 1건 */
	Optional<AnalysisRequest> findTopByAttemptIdOrderByRequestedAtDesc(Long attemptId);

	List<AnalysisRequest> findByAttemptIdIn(Collection<Long> attemptIds);

	/** 여러 시도의 최신 분석 상태를 한 번에 (기록 목록용). 요청이 없는 시도는 map 에 없다. */
	default Map<Long, AnalysisStatus> latestStatusByAttemptIds(Collection<Long> attemptIds) {
		if (attemptIds.isEmpty()) {
			return Map.of();
		}
		BinaryOperator<AnalysisRequest> newer = (a, b) -> a.getRequestedAt().isAfter(b.getRequestedAt()) ? a : b;
		return findByAttemptIdIn(attemptIds).stream()
				.collect(Collectors.toMap(AnalysisRequest::getAttemptId, r -> r, newer))
				.entrySet().stream()
				.collect(Collectors.toMap(Map.Entry::getKey, e -> e.getValue().getStatus()));
	}
}
