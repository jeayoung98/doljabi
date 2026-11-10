package com.doljabi.leaderboard;

import com.doljabi.attempt.Attempt;
import org.springframework.data.jpa.repository.Query;
import org.springframework.data.repository.Repository;

import java.time.Instant;
import java.util.List;

/**
 * 리더보드 집계 (명세 801 집계 정책). JPQL 로는 KST 날짜 자르기가 안 돼서 PostgreSQL 네이티브 SQL 을 쓴다.
 * 대상: TOPPED + APP + 회원 ACTIVE + v_grade. 같은 회원·암장·색·KST 날짜는 1회만 센다.
 */
public interface LeaderboardRepository extends Repository<Attempt, Long> {

	interface Row {
		Long getUserId();

		String getNickname();

		Long getToppedCount();

		Instant getLastAt();
	}

	/** 전체 기간 */
	@Query(nativeQuery = true, value = """
			select t.user_id as userId, u.nickname as nickname, count(*) as toppedCount, max(t.last_at) as lastAt
			from (
			    select a.user_id, a.gym_id, a.color_grade_id,
			           (a.recorded_at at time zone 'Asia/Seoul')::date as d,
			           max(a.recorded_at) as last_at
			    from attempt a
			    join gym_color_grade c on c.id = a.color_grade_id
			    join users u on u.id = a.user_id
			    where a.result = 'TOPPED' and a.source = 'APP' and u.status = 'ACTIVE' and c.v_grade = :vGrade
			    group by a.user_id, a.gym_id, a.color_grade_id, d
			) t
			join users u on u.id = t.user_id
			group by t.user_id, u.nickname
			order by count(*) desc, max(t.last_at) asc
			""")
	List<Row> rankAll(int vGrade);

	@Query(nativeQuery = true, value = """
			select t.user_id as userId, u.nickname as nickname, count(*) as toppedCount, max(t.last_at) as lastAt
			from (
			    select a.user_id, a.gym_id, a.color_grade_id,
			           (a.recorded_at at time zone 'Asia/Seoul')::date as d,
			           max(a.recorded_at) as last_at
			    from attempt a
			    join gym_color_grade c on c.id = a.color_grade_id
			    join users u on u.id = a.user_id
			    where a.result = 'TOPPED' and a.source = 'APP' and u.status = 'ACTIVE' and c.v_grade = :vGrade
			      and a.recorded_at >= :start and a.recorded_at < :end
			    group by a.user_id, a.gym_id, a.color_grade_id, d
			) t
			join users u on u.id = t.user_id
			group by t.user_id, u.nickname
			order by count(*) desc, max(t.last_at) asc
			""")
	List<Row> rankBetween(int vGrade, Instant start, Instant end);
}
