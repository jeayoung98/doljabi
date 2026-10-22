package com.doljabi.leaderboard;

import com.doljabi.common.Times;

import java.time.DayOfWeek;
import java.time.Instant;
import java.time.LocalTime;
import java.time.ZonedDateTime;
import java.time.format.DateTimeFormatter;
import java.time.temporal.TemporalAdjusters;

/** 주간 집계 구간 [start, end). 월요일 07:00 KST 에 시작한다 (P-28). */
public record WeekWindow(Instant start, Instant end) {

	private static final LocalTime RESET_TIME = LocalTime.of(7, 0);
	private static final DateTimeFormatter KEY_DATE = DateTimeFormatter.ofPattern("yyyyMMdd").withZone(Times.KST);

	/** now 가 속한 주 */
	public static WeekWindow containing(Instant now) {
		ZonedDateTime kst = now.atZone(Times.KST);
		ZonedDateTime monday = kst.with(TemporalAdjusters.previousOrSame(DayOfWeek.MONDAY)).with(RESET_TIME);
		if (monday.isAfter(kst)) {               // 월요일 00:00~07:00 는 아직 지난 주
			monday = monday.minusWeeks(1);
		}
		return new WeekWindow(monday.toInstant(), monday.plusWeeks(1).toInstant());
	}

	public WeekWindow previous() {
		return new WeekWindow(start.atZone(Times.KST).minusWeeks(1).toInstant(), start);
	}

	/** Redis 키에 쓰는 주 시작일 */
	public String keyDate() {
		return KEY_DATE.format(start);
	}
}
