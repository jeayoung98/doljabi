package com.doljabi.attempt;

import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Query;

import java.util.List;
import java.util.Optional;

public interface VideoRepository extends JpaRepository<Video, Long> {

	Optional<Video> findByAttemptId(Long attemptId);

	/** 탈퇴 삭제용: 회원의 S3 키 전부 */
	@Query("select v.s3Key from Video v where v.userId = :userId")
	List<String> findS3KeysByUserId(Long userId);
}
