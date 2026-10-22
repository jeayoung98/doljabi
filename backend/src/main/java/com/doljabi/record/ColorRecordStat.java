package com.doljabi.record;

/** JPQL 집계 결과 (AttemptRepository.colorStats) */
public record ColorRecordStat(Long colorGradeId, long attemptCount, long toppedCount) {
}
