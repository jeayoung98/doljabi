package com.doljabi.leaderboard;

import lombok.extern.slf4j.Slf4j;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.stereotype.Component;
import tools.jackson.databind.json.JsonMapper;
import tools.jackson.core.type.TypeReference;

import java.time.Duration;
import java.util.List;
import java.util.Optional;
import java.util.Set;

/**
 * 순위 캐시. 키 이름은 ERD 그대로(lb:all:v{grade}, lb:week:{yyyyMMdd}:v{grade}), TTL 10분.
 * ponytail: ERD 는 ZSET 이지만 동점 규칙(마지막 완등 시각) 때문에 점수 하나로 표현이 안 돼 계산된 순위 목록을 JSON 문자열로 넣는다.
 * Redis 장애 시에는 캐시를 건너뛰고 DB 결과를 그대로 쓴다 (명세 801).
 */
@Slf4j
@Component
public class LeaderboardCache {

	static final Duration TTL = Duration.ofMinutes(10);
	private static final TypeReference<List<LeaderboardService.Ranking>> LIST = new TypeReference<>() {
	};

	private final StringRedisTemplate redis;
	private final JsonMapper json;

	public LeaderboardCache(StringRedisTemplate redis, JsonMapper json) {
		this.redis = redis;
		this.json = json;
	}

	public static String allKey(int vGrade) {
		return "lb:all:v" + vGrade;
	}

	public static String weekKey(WeekWindow week, int vGrade) {
		return "lb:week:" + week.keyDate() + ":v" + vGrade;
	}

	public Optional<List<LeaderboardService.Ranking>> get(String key) {
		try {
			String v = redis.opsForValue().get(key);
			return v == null ? Optional.empty() : Optional.of(json.readValue(v, LIST));
		}
		catch (RuntimeException e) {
			log.warn("리더보드 캐시 조회 실패 key={}", key, e);
			return Optional.empty();
		}
	}

	public void put(String key, List<LeaderboardService.Ranking> rankings) {
		try {
			redis.opsForValue().set(key, json.writeValueAsString(rankings), TTL);
		}
		catch (RuntimeException e) {
			log.warn("리더보드 캐시 저장 실패 key={}", key, e);
		}
	}

	/** 시도 저장(TOPPED+APP) 뒤: 해당 V등급의 전체 키와 이번 주 키 삭제 */
	public void evict(int vGrade) {
		delete(Set.of(allKey(vGrade), weekKey(WeekWindow.containing(java.time.Instant.now()), vGrade)));
	}

	/** 탈퇴 요청 시: 모든 lb:* 키 삭제 */
	public void evictAll() {
		try {
			Set<String> keys = redis.keys("lb:*");
			if (keys != null && !keys.isEmpty()) {
				redis.delete(keys);
			}
		}
		catch (RuntimeException e) {
			log.warn("리더보드 캐시 전체 삭제 실패", e);
		}
	}

	private void delete(Set<String> keys) {
		try {
			redis.delete(keys);
		}
		catch (RuntimeException e) {
			log.warn("리더보드 캐시 삭제 실패 keys={}", keys, e);
		}
	}
}
