package com.doljabi.record;

import java.time.Instant;

/** JPQL 집계 결과 (AttemptRepository.gymStats) */
public record GymRecordStat(Long gymId, String name, long attemptCount, long toppedCount, Instant lastVisitedAt) {
}
