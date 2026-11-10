package com.doljabi.user;

import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Component;

import java.time.Duration;
import java.time.Instant;
import java.util.List;

/**
 * 매일 04:00 KST 에 탈퇴 30일 지난 회원을 삭제한다.
 * 서버가 여러 대여도 한 번만 돌도록 Redis 락(lock:withdraw-cleanup, TTL 30분)을 잡는다 (ERD §4).
 */
@Slf4j
@Component
@RequiredArgsConstructor
public class WithdrawCleanupScheduler {

	static final String LOCK_KEY = "lock:withdraw-cleanup";
	static final Duration LOCK_TTL = Duration.ofMinutes(30);

	private final UserRepository userRepository;
	private final WithdrawCleanupTxService tx;
	private final StringRedisTemplate redis;

	@Scheduled(cron = "0 0 4 * * *", zone = "Asia/Seoul")
	public void run() {
		if (!Boolean.TRUE.equals(redis.opsForValue().setIfAbsent(LOCK_KEY, "1", LOCK_TTL))) {   // SET NX
			log.info("탈퇴 삭제: 다른 인스턴스가 실행 중이라 건너뜀");
			return;
		}
		try {
			cleanup();
		}
		finally {
			redis.delete(LOCK_KEY);
		}
	}

	/** 삭제한 회원 수. 한 명이 실패해도 나머지는 계속한다. */
	public int cleanup() {
		Instant cutoff = Instant.now().minus(UserService.WITHDRAW_GRACE);
		List<Long> ids = userRepository.findWithdrawExpiredIds(cutoff);
		int done = 0;
		for (Long id : ids) {
			try {
				tx.deleteUser(id);
				done++;
			}
			catch (RuntimeException e) {
				log.warn("탈퇴 삭제 실패 userId={} (다음 실행에서 재시도)", id, e);
			}
		}
		log.info("탈퇴 삭제 완료: 대상 {}명, 삭제 {}명", ids.size(), done);
		return done;
	}
}
