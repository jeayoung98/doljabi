package com.doljabi.common;

import java.time.Instant;
import java.time.OffsetDateTime;
import java.time.ZoneId;

/** 시각은 DB·엔티티에서 Instant, 응답에서는 KST 오프셋(+09:00)으로 보여준다. */
public final class Times {

	public static final ZoneId KST = ZoneId.of("Asia/Seoul");

	private Times() {
	}

	public static OffsetDateTime kst(Instant instant) {
		return instant == null ? null : instant.atZone(KST).toOffsetDateTime();
	}
}
