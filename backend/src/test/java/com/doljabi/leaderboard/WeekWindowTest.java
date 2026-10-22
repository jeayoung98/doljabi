package com.doljabi.leaderboard;

import org.junit.jupiter.api.Test;

import java.time.Instant;

import static org.junit.jupiter.api.Assertions.assertEquals;

/** 주간 경계 = 월요일 07:00 KST (P-28). 2026-10-19 은 월요일. */
class WeekWindowTest {

	private static final Instant MON_0700 = Instant.parse("2026-10-18T22:00:00Z");   // 10/19 07:00 KST

	@Test
	void mondayAfterSeven_isThisWeek() {
		WeekWindow w = WeekWindow.containing(Instant.parse("2026-10-19T01:30:00Z"));   // 10/19 10:30 KST
		assertEquals(MON_0700, w.start());
		assertEquals(Instant.parse("2026-10-25T22:00:00Z"), w.end());                 // 10/26 07:00 KST
		assertEquals("20261019", w.keyDate());
	}

	@Test
	void mondayBeforeSeven_isStillLastWeek() {
		WeekWindow w = WeekWindow.containing(Instant.parse("2026-10-18T20:00:00Z"));   // 10/19 05:00 KST
		assertEquals(Instant.parse("2026-10-11T22:00:00Z"), w.start());               // 10/12 07:00 KST
		assertEquals(MON_0700, w.end());
	}

	@Test
	void sunday_belongsToWeekStartedOnPreviousMonday() {
		WeekWindow w = WeekWindow.containing(Instant.parse("2026-10-25T12:00:00Z"));   // 10/25(일) 21:00 KST
		assertEquals(MON_0700, w.start());
		assertEquals(w.start(), w.previous().end());
	}
}
