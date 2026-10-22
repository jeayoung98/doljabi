package com.doljabi.gym;

import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Query;

import java.util.Collection;
import java.util.List;

public interface RouteAnswerRepository extends JpaRepository<RouteAnswer, Long> {

	@Query("select r.problemId from RouteAnswer r where r.problemId in :problemIds")
	List<Long> findProblemIdsWithAnswer(Collection<Long> problemIds);
}
