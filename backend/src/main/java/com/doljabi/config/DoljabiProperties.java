package com.doljabi.config;

import org.springframework.boot.context.properties.ConfigurationProperties;

import java.time.Duration;

/** application.yml 의 doljabi.* 설정. */
@ConfigurationProperties("doljabi")
public record DoljabiProperties(Token token, Google google, Gym gym, Ai ai, Storage storage) {

	/** S3 (또는 S3 호환 MinIO). stub=true 면 S3 없이 가짜 URL. endpoint 가 비면 AWS 가상 호스트 주소 */
	public record Storage(boolean stub, String bucket, String region, String accessKey, String secretKey, String endpoint) {
	}

	/** 로그인 토큰(Redis 저장) 수명 */
	public record Token(Duration accessTtl, Duration refreshTtl) {
	}

	public record Google(String clientId) {
	}

	public record Gym(int nearbyRadiusM) {
	}

	public record Ai(String baseUrl) {
	}
}
