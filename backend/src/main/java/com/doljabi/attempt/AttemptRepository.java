package com.doljabi.attempt;

import com.doljabi.record.ColorRecordStat;
import com.doljabi.record.GymRecordStat;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.Pageable;
import org.springframework.data.jpa.repository.EntityGraph;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Query;

import java.time.Instant;
import java.util.List;

public interface AttemptRepository extends JpaRepository<Attempt, Long> {

	/** 탈퇴 삭제용. video·analysis_request·analysis_result 는 DB FK ON DELETE CASCADE 로 같이 지워진다 */
	void deleteByUserId(Long userId);

	/** 701. 내 시도를 암장별로 묶어 집계. 비활성 암장도 포함, 최근 방문순. */
	@Query("""
			select new com.doljabi.record.GymRecordStat(g.id, g.name, count(a),
				sum(case when a.result = com.doljabi.attempt.AttemptResult.TOPPED then 1L else 0L end),
				max(a.recordedAt))
			from Attempt a join a.gym g
			where a.userId = :userId
			group by g.id, g.name
			order by max(a.recordedAt) desc
			""")
	List<GymRecordStat> gymStats(Long userId);

	/** 702. 한 암장 안에서 색별 집계 (시도가 있는 색만 나온다. 없는 색은 서비스가 0 으로 채운다) */
	@Query("""
			select new com.doljabi.record.ColorRecordStat(a.colorGrade.id, count(a),
				sum(case when a.result = com.doljabi.attempt.AttemptResult.TOPPED then 1L else 0L end))
			from Attempt a
			where a.userId = :userId and a.gym.id = :gymId
			group by a.colorGrade.id
			""")
	List<ColorRecordStat> colorStats(Long userId, Long gymId);

	@EntityGraph(attributePaths = { "gym", "colorGrade" })
	Page<Attempt> findByUserIdAndGymId(Long userId, Long gymId, Pageable pageable);

	@EntityGraph(attributePaths = { "gym", "colorGrade" })
	Page<Attempt> findByUserIdAndGymIdAndColorGradeId(Long userId, Long gymId, Long colorGradeId, Pageable pageable);

	/** 703. 날짜 구간 [from, to) */
	@EntityGraph(attributePaths = { "gym", "colorGrade" })
	Page<Attempt> findByUserIdAndRecordedAtGreaterThanEqualAndRecordedAtLessThan(Long userId, Instant from, Instant to,
			Pageable pageable);
}
