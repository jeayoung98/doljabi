package com.doljabi.auth;

import com.doljabi.config.DoljabiProperties;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.stereotype.Component;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Duration;
import java.util.HexFormat;

/** Redis auth:refresh:{userId} 에 Refresh 토큰의 SHA-256 해시를 TTL 14일로 보관한다. 회원당 1개. */
@Component
public class RefreshTokenStore {

	private final StringRedisTemplate redis;
	private final Duration ttl;

	public RefreshTokenStore(StringRedisTemplate redis, DoljabiProperties props) {
		this.redis = redis;
		this.ttl = props.token().refreshTtl();
	}

	public void save(Long userId, String refreshToken) {
		redis.opsForValue().set(key(userId), hash(refreshToken), ttl);
	}

	public boolean matches(Long userId, String refreshToken) {
		return hash(refreshToken).equals(redis.opsForValue().get(key(userId)));
	}

	public void delete(Long userId) {
		redis.delete(key(userId));
	}

	private static String key(Long userId) {
		return "auth:refresh:" + userId;
	}

	private static String hash(String value) {
		try {
			byte[] digest = MessageDigest.getInstance("SHA-256").digest(value.getBytes(StandardCharsets.UTF_8));
			return HexFormat.of().formatHex(digest);
		}
		catch (NoSuchAlgorithmException e) {
			throw new IllegalStateException(e);
		}
	}
}
