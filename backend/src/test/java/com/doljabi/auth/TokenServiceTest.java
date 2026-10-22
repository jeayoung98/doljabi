package com.doljabi.auth;

import com.doljabi.common.ApiException;
import com.doljabi.common.ErrorCode;
import com.doljabi.config.DoljabiProperties;
import org.junit.jupiter.api.Test;

import java.time.Duration;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/** Redis 없이 도는 부분(토큰 형식·난수)만 검사한다. Access 토큰 저장·조회는 Redis 를 띄운 뒤 Swagger 로 확인한다. */
class TokenServiceTest {

	private static final DoljabiProperties PROPS = new DoljabiProperties(
			new DoljabiProperties.Token(Duration.ofHours(1), Duration.ofDays(14)),
			new DoljabiProperties.Google(""), new DoljabiProperties.Gym(1000), new DoljabiProperties.Ai(""),
			new DoljabiProperties.Storage(true, "", "", "", "", ""));

	private final TokenService service = new TokenService(null, PROPS);   // Redis 는 안 쓰는 메서드만 호출

	@Test
	void refreshToken_carriesUserId() {
		String token = service.issueRefresh(42L);
		assertEquals(42L, service.parseRefresh(token));
		assertNotEquals(token, service.issueRefresh(42L), "같은 회원이라도 매번 다른 토큰");
	}

	@Test
	void refreshToken_invalidFormat() {
		for (String bad : new String[] { "garbage", "abc.def", "42.", ".abc", "" }) {
			ApiException e = assertThrows(ApiException.class, () -> service.parseRefresh(bad), bad);
			assertEquals(ErrorCode.INVALID_REFRESH_TOKEN, e.getCode());
		}
	}

	@Test
	void random_isLongAndUrlSafe() {
		String r = TokenService.random();
		assertEquals(43, r.length());
		assertEquals(r, r.replaceAll("[^A-Za-z0-9_-]", ""));
	}
}
