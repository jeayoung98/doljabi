package com.doljabi.gym;

import org.springframework.data.jpa.repository.EntityGraph;
import org.springframework.data.jpa.repository.JpaRepository;

import java.util.List;
import java.util.Optional;

public interface ProblemRepository extends JpaRepository<Problem, Long> {

	@EntityGraph(attributePaths = "colorGrade")
	List<Problem> findAllByGymIdAndActiveTrueOrderByWallSectionAscNameAsc(Long gymId);

	@EntityGraph(attributePaths = "colorGrade")
	List<Problem> findAllByGymIdAndColorGradeIdAndActiveTrueOrderByWallSectionAscNameAsc(Long gymId, Long colorGradeId);

	Optional<Problem> findByIdAndActiveTrue(Long id);
}
