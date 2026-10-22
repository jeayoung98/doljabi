package com.doljabi.auth;

import com.doljabi.common.ApiException;
import com.doljabi.common.ErrorCode;
import com.doljabi.config.DoljabiProperties;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.stereotype.Component;

import java.security.SecureRandom;
import java.time.Duration;
import java.util.Base64;

/**
 * 로그인 토큰 발급·검증. JWT 가 아니라 서버가 만든 랜덤 문자열이고, 유효한 토큰은 전부 Redis 에 있다.
 * - Access  : 랜덤 문자열. Redis auth:access:{token} → userId (TTL 1시간). 요청마다 Redis 에서 찾는다.
 * - Refresh : "{userId}.{랜덤}". 해시를 Redis auth:refresh:{userId} 에 둔다 (RefreshTokenStore, TTL 14일).
 */
@Component
public class TokenService {

	private static final SecureRandom RANDOM = new SecureRandom();
	private static final String ACCESS_KEY_PREFIX = "auth:access:";

	private final StringRedisTemplate redis;
	private final Duration accessTtl;

	public TokenService(StringRedisTemplate redis, DoljabiProperties props) {
		this.redis = redis;
		this.accessTtl = props.token().accessTtl();
	}

	public String issueAccess(Long userId) {
		String token = random();
		redis.opsForValue().set(ACCESS_KEY_PREFIX + token, String.valueOf(userId), accessTtl);
		return token;
	}

	/** userId 를 앞에 붙여 두면 재발급 때 Redis 키(auth:refresh:{userId})를 바로 찾을 수 있다. */
	public String issueRefresh(Long userId) {
		return userId + "." + random();
	}

	/** Access 토큰 검증. Redis 에 없으면 만료(또는 모르는 토큰) → TOKEN_EXPIRED. 앱은 재발급을 시도한다. */
	public Long parseAccess(String token) {
		String userId = redis.opsForValue().get(ACCESS_KEY_PREFIX + token);
		if (userId == null) {
			throw new ApiException(ErrorCode.TOKEN_EXPIRED);
		}
		return Long.parseLong(userId);
	}

	/** Refresh 토큰 형식 검증만 한다. Redis 값 비교는 AuthService 가 RefreshTokenStore 로 한다. */
	public Long parseRefresh(String token) {
		int dot = token == null ? -1 : token.indexOf('.');
		if (dot <= 0 || dot == token.length() - 1) {
			throw new ApiException(ErrorCode.INVALID_REFRESH_TOKEN);
		}
		try {
			return Long.parseLong(token.substring(0, dot));
		}
		catch (NumberFormatException e) {
			throw new ApiException(ErrorCode.INVALID_REFRESH_TOKEN);
		}
	}

	/** 32바이트 난수를 URL-safe Base64 로 (43자). 추측 불가능하므로 서명이 필요 없다. */
	static String random() {
		byte[] bytes = new byte[32];
		RANDOM.nextBytes(bytes);
		return Base64.getUrlEncoder().withoutPadding().encodeToString(bytes);
	}
}
