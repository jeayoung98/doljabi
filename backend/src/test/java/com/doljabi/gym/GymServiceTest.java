package com.doljabi.gym;

import org.junit.jupiter.api.Test;
import org.springframework.test.util.ReflectionTestUtils;

import java.math.BigDecimal;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Haversine 거리 계산 검사. API 명세 예시: 강남역 근처 → 더클라임 강남 268m. */
class GymServiceTest {

	private static Gym gym(double lat, double lon) {
		Gym g = new Gym();   // 같은 패키지라 protected 생성자 접근 가능
		ReflectionTestUtils.setField(g, "latitude", BigDecimal.valueOf(lat));
		ReflectionTestUtils.setField(g, "longitude", BigDecimal.valueOf(lon));
		return g;
	}

	@Test
	void distance_matchesSpecExample() {
		int d = GymService.distanceM(37.501274, 127.039585, gym(37.500812, 127.036590));
		assertTrue(Math.abs(d - 268) <= 5, "distance was " + d);
	}

	@Test
	void distance_samePointIsZero() {
		assertEquals(0, GymService.distanceM(37.5, 127.0, gym(37.5, 127.0)));
	}
}
