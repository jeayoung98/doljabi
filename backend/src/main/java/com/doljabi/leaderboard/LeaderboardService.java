package com.doljabi.leaderboard;

import com.doljabi.common.ApiException;
import com.doljabi.common.ErrorCode;
import lombok.RequiredArgsConstructor;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.time.Instant;
import java.util.ArrayList;
import java.util.List;

/** 리더보드 (명세 801). 캐시 → 없으면 DB 집계 → 캐시 저장. */
@Service
@RequiredArgsConstructor
@Transactional(readOnly = true)
public class LeaderboardService {

	public static final int DEFAULT_SIZE = 50;
	public static final int MAX_SIZE = 100;

	private final LeaderboardRepository repository;
	private final LeaderboardCache cache;

	public enum Period { ALL, WEEKLY }

	/** 캐시에 통째로 저장되는 단위. rank 는 1부터, 건너뛰지 않는다. */
	public record Ranking(int rank, Long userId, String nickname, long toppedCount) {
	}

	public record MyRank(int rank, long toppedCount) {
	}

	public record Board(Instant startAt, Instant endAt, List<Ranking> rankings, MyRank me) {
	}

	public record Result(Period period, int vGrade, Board overall, Board thisWeek, Board lastWeek) {
	}

	public Result get(Long userId, Period period, int vGrade, int size) {
		if (period == null || vGrade < 0 || vGrade > 15 || size < 1 || size > MAX_SIZE) {
			throw new ApiException(ErrorCode.INVALID_REQUEST);
		}
		if (period == Period.ALL) {
			List<Ranking> all = cache.get(LeaderboardCache.allKey(vGrade))
					.orElseGet(() -> compute(LeaderboardCache.allKey(vGrade), repository.rankAll(vGrade)));
			return new Result(period, vGrade, board(null, all, userId, size), null, null);
		}
		WeekWindow thisWeek = WeekWindow.containing(Instant.now());
		WeekWindow lastWeek = thisWeek.previous();
		return new Result(period, vGrade, null,
				board(thisWeek, weekly(thisWeek, vGrade), userId, size),
				board(lastWeek, weekly(lastWeek, vGrade), userId, size));
	}

	private List<Ranking> weekly(WeekWindow week, int vGrade) {
		String key = LeaderboardCache.weekKey(week, vGrade);
		return cache.get(key).orElseGet(() -> compute(key, repository.rankBetween(vGrade, week.start(), week.end())));
	}

	/** DB 집계 결과(이미 정렬됨)에 순위를 매기고 캐시에 넣는다 */
	private List<Ranking> compute(String key, List<LeaderboardRepository.Row> rows) {
		List<Ranking> rankings = new ArrayList<>(rows.size());
		for (int i = 0; i < rows.size(); i++) {
			LeaderboardRepository.Row r = rows.get(i);
			rankings.add(new Ranking(i + 1, r.getUserId(), r.getNickname(), r.getToppedCount()));
		}
		cache.put(key, rankings);
		return rankings;
	}

	private static Board board(WeekWindow week, List<Ranking> rankings, Long userId, int size) {
		MyRank me = rankings.stream().filter(r -> r.userId().equals(userId)).findFirst()
				.map(r -> new MyRank(r.rank(), r.toppedCount())).orElse(null);
		List<Ranking> top = rankings.size() > size ? rankings.subList(0, size) : rankings;
		return new Board(week == null ? null : week.start(), week == null ? null : week.end(), top, me);
	}
}
