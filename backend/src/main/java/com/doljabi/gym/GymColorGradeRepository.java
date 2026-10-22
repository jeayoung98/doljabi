package com.doljabi.gym;

import org.springframework.data.jpa.repository.JpaRepository;

import java.util.List;
import java.util.Optional;

public interface GymColorGradeRepository extends JpaRepository<GymColorGrade, Long> {

	List<GymColorGrade> findAllByGymIdOrderBySortOrder(Long gymId);

	Optional<GymColorGrade> findByIdAndGymId(Long id, Long gymId);
}
