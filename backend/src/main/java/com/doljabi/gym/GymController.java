package com.doljabi.gym;

import com.doljabi.auth.OnboardingRequired;
import com.doljabi.common.ApiResponse;
import com.doljabi.common.PageResponse;
import com.doljabi.common.Times;
import lombok.RequiredArgsConstructor;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import tools.jackson.databind.JsonNode;
import tools.jackson.databind.json.JsonMapper;

import java.math.BigDecimal;
import java.time.OffsetDateTime;
import java.util.List;

/** 암장·문제·정답지 조회. 전부 온보딩 완료 회원만. */
@RestController
@RequestMapping("/api/v1")
@RequiredArgsConstructor
@OnboardingRequired
public class GymController {

	private final GymService gymService;
	private final JsonMapper json;

	public record GymDetail(Long gymId, String name, String address, BigDecimal latitude, BigDecimal longitude,
			Integer distanceM) {
	}

	public record NearbyResponse(GymDetail gym) {
	}

	/** 401. 근처 암장 조회 */
	@GetMapping("/gyms/nearby")
	public ApiResponse<NearbyResponse> nearby(@RequestParam double latitude, @RequestParam double longitude) {
		GymService.GymWithDistance found = gymService.nearby(latitude, longitude);
		if (found == null) {
			return ApiResponse.ok("근처에 등록된 암장이 없습니다.", new NearbyResponse(null));
		}
		Gym g = found.gym();
		return ApiResponse.ok("조회에 성공했습니다.", new NearbyResponse(new GymDetail(
				g.getId(), g.getName(), g.getAddress(), g.getLatitude(), g.getLongitude(), found.distanceM())));
	}

	public record GymSummary(Long gymId, String name, String address, Integer distanceM) {
	}

	/** 402. 암장 목록 조회 */
	@GetMapping("/gyms")
	public ApiResponse<PageResponse<GymSummary>> list(
			@RequestParam(required = false) Double latitude,
			@RequestParam(required = false) Double longitude,
			@RequestParam(required = false) String keyword,
			@RequestParam(defaultValue = "0") int page,
			@RequestParam(defaultValue = "" + PageResponse.DEFAULT_SIZE) int size) {
		PageResponse<GymService.GymWithDistance> result = gymService.list(latitude, longitude, keyword, page, size);
		List<GymSummary> content = result.content().stream()
				.map(g -> new GymSummary(g.gym().getId(), g.gym().getName(), g.gym().getAddress(), g.distanceM()))
				.toList();
		return ApiResponse.ok("조회에 성공했습니다.", new PageResponse<>(
				content, result.page(), result.size(), result.totalElements(), result.hasNext()));
	}

	public record Color(Long colorGradeId, String colorName, String colorHex, int vGrade) {
	}

	public record ColorsResponse(Long gymId, List<Color> colors) {
	}

	/** 403. 암장 색·V등급 조회 */
	@GetMapping("/gyms/{gymId}/colors")
	public ApiResponse<ColorsResponse> colors(@PathVariable Long gymId) {
		List<Color> colors = gymService.colors(gymId).stream()
				.map(c -> new Color(c.getId(), c.getColorName(), c.getColorHex(), c.getVGrade()))
				.toList();
		return ApiResponse.ok("조회에 성공했습니다.", new ColorsResponse(gymId, colors));
	}

	public record ProblemItem(Long problemId, String name, String wallSection, Long colorGradeId, String colorName,
			int vGrade, boolean hasAnswer) {
	}

	public record ProblemsResponse(Long gymId, List<ProblemItem> problems) {
	}

	/** 404. 문제 목록 조회 */
	@GetMapping("/gyms/{gymId}/problems")
	public ApiResponse<ProblemsResponse> problems(@PathVariable Long gymId,
			@RequestParam(required = false) Long colorGradeId) {
		List<ProblemItem> problems = gymService.problems(gymId, colorGradeId).stream()
				.map(pa -> {
					Problem p = pa.problem();
					GymColorGrade c = p.getColorGrade();
					return new ProblemItem(p.getId(), p.getName(), p.getWallSection(),
							c.getId(), c.getColorName(), c.getVGrade(), pa.hasAnswer());
				})
				.toList();
		return ApiResponse.ok("조회에 성공했습니다.", new ProblemsResponse(gymId, problems));
	}

	public record RouteAnswerResponse(Long problemId, int version, int stepCount, JsonNode steps,
			OffsetDateTime updatedAt) {
	}

	/** 405. 정답지 조회 (선로드) */
	@GetMapping("/problems/{problemId}/route-answer")
	public ApiResponse<RouteAnswerResponse> routeAnswer(@PathVariable Long problemId) {
		RouteAnswer r = gymService.routeAnswer(problemId);
		return ApiResponse.ok("조회에 성공했습니다.", new RouteAnswerResponse(
				r.getProblemId(), r.getVersion(), r.getStepCount(), json.readTree(r.getSteps()),
				Times.kst(r.getUpdatedAt())));
	}
}
