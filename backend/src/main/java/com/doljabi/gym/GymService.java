package com.doljabi.gym;

import com.doljabi.common.ApiException;
import com.doljabi.common.ErrorCode;
import com.doljabi.common.PageResponse;
import com.doljabi.config.DoljabiProperties;
import lombok.RequiredArgsConstructor;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.util.Comparator;
import java.util.List;
import java.util.Set;
import java.util.stream.Collectors;

@Service
@RequiredArgsConstructor
@Transactional(readOnly = true)
public class GymService {

	private static final double EARTH_RADIUS_M = 6_371_000d;

	private final GymRepository gymRepository;
	private final GymColorGradeRepository colorGradeRepository;
	private final ProblemRepository problemRepository;
	private final RouteAnswerRepository routeAnswerRepository;
	private final DoljabiProperties props;

	public record GymWithDistance(Gym gym, Integer distanceM) {
	}

	/** 401. 가장 가까운 암장 1곳. 반경(기본 1000m) 밖이면 null. */
	public GymWithDistance nearby(double latitude, double longitude) {
		validateCoordinate(latitude, longitude);
		// ponytail: 암장이 수십 곳 수준이라 전부 읽어 자바에서 거리 계산. 수천 곳 넘으면 PostGIS 로.
		return gymRepository.findAllByActiveTrue().stream()
				.map(g -> new GymWithDistance(g, distanceM(latitude, longitude, g)))
				.filter(g -> g.distanceM() <= props.gym().nearbyRadiusM())
				.min(Comparator.comparingInt(GymWithDistance::distanceM))
				.orElse(null);
	}

	/** 402. 목록. 좌표가 있으면 거리순, 없으면 이름순. */
	public PageResponse<GymWithDistance> list(Double latitude, Double longitude, String keyword, int page, int size) {
		if ((latitude == null) != (longitude == null)) {
			throw new ApiException(ErrorCode.INVALID_REQUEST);
		}
		if (page < 0 || size < 1 || size > PageResponse.MAX_SIZE) {
			throw new ApiException(ErrorCode.INVALID_REQUEST);
		}
		if (keyword != null && keyword.length() > 50) {
			throw new ApiException(ErrorCode.INVALID_REQUEST);
		}
		boolean withCoord = latitude != null;
		if (withCoord) {
			validateCoordinate(latitude, longitude);
		}
		List<GymWithDistance> all = gymRepository.findAllByActiveTrue().stream()
				.filter(g -> keyword == null || keyword.isBlank()
						|| g.getName().toLowerCase().contains(keyword.strip().toLowerCase()))
				.map(g -> new GymWithDistance(g, withCoord ? distanceM(latitude, longitude, g) : null))
				.sorted(withCoord
						? Comparator.comparingInt(GymWithDistance::distanceM)
						: Comparator.comparing(g -> g.gym().getName()))
				.toList();
		return PageResponse.slice(all, page, size);
	}

	public Gym getActiveGym(Long gymId) {
		return gymRepository.findByIdAndActiveTrue(gymId).orElseThrow(() -> new ApiException(ErrorCode.GYM_NOT_FOUND));
	}

	/** 403. 암장 색·V등급 */
	public List<GymColorGrade> colors(Long gymId) {
		getActiveGym(gymId);
		return colorGradeRepository.findAllByGymIdOrderBySortOrder(gymId);
	}

	public record ProblemWithAnswer(Problem problem, boolean hasAnswer) {
	}

	/** 404. 문제 목록 + 정답지 유무 */
	public List<ProblemWithAnswer> problems(Long gymId, Long colorGradeId) {
		getActiveGym(gymId);
		List<Problem> problems;
		if (colorGradeId == null) {
			problems = problemRepository.findAllByGymIdAndActiveTrueOrderByWallSectionAscNameAsc(gymId);
		}
		else {
			colorGradeRepository.findByIdAndGymId(colorGradeId, gymId)
					.orElseThrow(() -> new ApiException(ErrorCode.COLOR_NOT_IN_GYM));
			problems = problemRepository.findAllByGymIdAndColorGradeIdAndActiveTrueOrderByWallSectionAscNameAsc(gymId, colorGradeId);
		}
		Set<Long> withAnswer = problems.isEmpty() ? Set.of()
				: routeAnswerRepository.findProblemIdsWithAnswer(problems.stream().map(Problem::getId).toList())
						.stream().collect(Collectors.toSet());
		return problems.stream().map(p -> new ProblemWithAnswer(p, withAnswer.contains(p.getId()))).toList();
	}

	/** 405. 정답지 (선로드) */
	public RouteAnswer routeAnswer(Long problemId) {
		problemRepository.findByIdAndActiveTrue(problemId)
				.orElseThrow(() -> new ApiException(ErrorCode.PROBLEM_NOT_FOUND));
		return routeAnswerRepository.findById(problemId)
				.orElseThrow(() -> new ApiException(ErrorCode.ROUTE_ANSWER_NOT_FOUND));
	}

	private static void validateCoordinate(double latitude, double longitude) {
		if (latitude < -90 || latitude > 90 || longitude < -180 || longitude > 180) {
			throw new ApiException(ErrorCode.INVALID_COORDINATE);
		}
	}

	/** Haversine 거리(m), 반올림 */
	static int distanceM(double lat1, double lon1, Gym gym) {
		double lat2 = gym.getLatitude().doubleValue();
		double lon2 = gym.getLongitude().doubleValue();
		double dLat = Math.toRadians(lat2 - lat1);
		double dLon = Math.toRadians(lon2 - lon1);
		double a = Math.sin(dLat / 2) * Math.sin(dLat / 2)
				+ Math.cos(Math.toRadians(lat1)) * Math.cos(Math.toRadians(lat2))
				* Math.sin(dLon / 2) * Math.sin(dLon / 2);
		return (int) Math.round(EARTH_RADIUS_M * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a)));
	}
}
