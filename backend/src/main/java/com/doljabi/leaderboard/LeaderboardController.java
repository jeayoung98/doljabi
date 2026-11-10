package com.doljabi.leaderboard;

import com.doljabi.auth.AuthUser;
import com.doljabi.auth.OnboardingRequired;
import com.doljabi.common.ApiResponse;
import com.doljabi.common.Times;
import com.fasterxml.jackson.annotation.JsonInclude;
import lombok.RequiredArgsConstructor;
import org.springframework.security.core.annotation.AuthenticationPrincipal;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

import java.time.OffsetDateTime;
import java.util.List;

@RestController
@RequestMapping("/api/v1/leaderboards")
@RequiredArgsConstructor
@OnboardingRequired
public class LeaderboardController {

	private final LeaderboardService leaderboardService;

	public record BoardView(OffsetDateTime startAt, OffsetDateTime endAt, List<LeaderboardService.Ranking> rankings,
			LeaderboardService.MyRank me) {
	}

	/** ALL 이면 overall 만, WEEKLY 면 thisWeek·lastWeek 만 내려간다 (null 필드는 생략). */
	@JsonInclude(JsonInclude.Include.NON_NULL)
	public record Response(LeaderboardService.Period period, int vGrade, BoardView overall, BoardView thisWeek,
			BoardView lastWeek) {
	}

	/** 801. 리더보드 조회 (기간별·난이도별) */
	@GetMapping
	public ApiResponse<Response> get(@AuthenticationPrincipal AuthUser auth,
			@RequestParam LeaderboardService.Period period,
			@RequestParam int vGrade,
			@RequestParam(defaultValue = "" + LeaderboardService.DEFAULT_SIZE) int size) {
		LeaderboardService.Result r = leaderboardService.get(auth.userId(), period, vGrade, size);
		return ApiResponse.ok("조회에 성공했습니다.", new Response(r.period(), r.vGrade(),
				view(r.overall()), view(r.thisWeek()), view(r.lastWeek())));
	}

	private static BoardView view(LeaderboardService.Board b) {
		return b == null ? null : new BoardView(Times.kst(b.startAt()), Times.kst(b.endAt()), b.rankings(), b.me());
	}
}
