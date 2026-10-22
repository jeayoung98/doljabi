package com.doljabi.user;

import com.doljabi.attempt.AttemptRepository;
import com.doljabi.attempt.VideoRepository;
import com.doljabi.attempt.VideoStorage;
import com.doljabi.bodyprofile.BodyProfileRepository;
import lombok.RequiredArgsConstructor;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.util.ArrayList;
import java.util.List;

/**
 * 탈퇴 30일 경과 회원 1명 삭제 (회원별 트랜잭션, 명세 205 스케줄러 명세 + ERD §5).
 * 순서: S3 키 목록 읽기 → S3 객체 삭제 → DB 연관 행 삭제 → users 는 google_sub·탈퇴 시각만 남기고 DELETED.
 * S3 삭제가 실패하면 예외로 롤백되어 DB 행이 남고, 다음 실행 때 다시 시도한다.
 */
@Service
@RequiredArgsConstructor
public class WithdrawCleanupTxService {

	private final UserRepository userRepository;
	private final UserConsentRepository consentRepository;
	private final BodyProfileRepository bodyProfileRepository;
	private final AttemptRepository attemptRepository;
	private final VideoRepository videoRepository;
	private final VideoStorage videoStorage;

	@Transactional
	public void deleteUser(Long userId) {
		User user = userRepository.findById(userId).orElseThrow();
		List<String> keys = new ArrayList<>(videoRepository.findS3KeysByUserId(userId));
		bodyProfileRepository.findById(userId).map(p -> p.getTposeImageKey()).ifPresent(keys::add);
		videoStorage.deleteObjects(keys);                 // 실패 시 예외 → 롤백 → 다음 실행에서 재시도

		attemptRepository.deleteByUserId(userId);         // video·analysis 는 FK CASCADE
		consentRepository.deleteByUserId(userId);
		bodyProfileRepository.deleteById(userId);
		user.markDeleted();
	}
}
