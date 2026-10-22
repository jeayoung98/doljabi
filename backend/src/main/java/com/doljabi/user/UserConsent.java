package com.doljabi.user;

import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.EnumType;
import jakarta.persistence.Enumerated;
import jakarta.persistence.GeneratedValue;
import jakarta.persistence.GenerationType;
import jakarta.persistence.Id;
import jakarta.persistence.Table;
import lombok.AccessLevel;
import lombok.Getter;
import lombok.NoArgsConstructor;

import java.time.Instant;

/** user_consent 테이블. 동의는 이력으로 쌓고, 항목별 최신 행이 현재 상태다. */
@Entity
@Table(name = "user_consent")
@Getter
@NoArgsConstructor(access = AccessLevel.PROTECTED)
public class UserConsent {

	@Id
	@GeneratedValue(strategy = GenerationType.IDENTITY)
	private Long id;

	@Column(name = "user_id", nullable = false)
	private Long userId;

	@Enumerated(EnumType.STRING)
	@Column(name = "consent_type", nullable = false, length = 20)
	private ConsentType consentType;

	@Column(nullable = false, length = 20)
	private String version;

	@Column(nullable = false)
	private boolean agreed;

	@Column(name = "agreed_at", nullable = false)
	private Instant agreedAt;

	public static UserConsent of(Long userId, ConsentType type, String version, boolean agreed, Instant agreedAt) {
		UserConsent c = new UserConsent();
		c.userId = userId;
		c.consentType = type;
		c.version = version;
		c.agreed = agreed;
		c.agreedAt = agreedAt;
		return c;
	}
}
