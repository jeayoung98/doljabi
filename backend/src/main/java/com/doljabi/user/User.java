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
import org.hibernate.annotations.CreationTimestamp;
import org.hibernate.annotations.UpdateTimestamp;

import java.time.Instant;

/** users 테이블. 회원 식별 키는 Google sub 다. */
@Entity
@Table(name = "users")
@Getter
@NoArgsConstructor(access = AccessLevel.PROTECTED)
public class User {

	@Id
	@GeneratedValue(strategy = GenerationType.IDENTITY)
	private Long id;

	@Column(name = "google_sub", nullable = false, length = 64)
	private String googleSub;

	@Column(length = 255)
	private String email;

	@Column(length = 12)
	private String nickname;

	@Enumerated(EnumType.STRING)
	@Column(nullable = false, length = 20)
	private UserStatus status;

	@Column(name = "onboarding_completed", nullable = false)
	private boolean onboardingCompleted;

	@Column(name = "withdraw_requested_at")
	private Instant withdrawRequestedAt;

	@CreationTimestamp
	@Column(name = "created_at", nullable = false, updatable = false)
	private Instant createdAt;

	@UpdateTimestamp
	@Column(name = "updated_at", nullable = false)
	private Instant updatedAt;

	public static User signUp(String googleSub, String email) {
		User u = new User();
		u.googleSub = googleSub;
		u.email = email;
		u.status = UserStatus.ACTIVE;
		u.onboardingCompleted = false;
		return u;
	}

	/** 탈퇴 유예 중 재로그인 → 복구 */
	public void restore() {
		this.status = UserStatus.ACTIVE;
		this.withdrawRequestedAt = null;
	}

	/** 탈퇴 요청: 30일 유예 시작 (P-03). 실제 삭제는 스케줄러가 한다. */
	public void requestWithdraw(Instant now) {
		this.status = UserStatus.WITHDRAW_PENDING;
		this.withdrawRequestedAt = now;
	}

	/** 30일 경과 삭제: google_sub·탈퇴 시각만 남기고 개인정보를 비운다 (재가입 식별용) */
	public void markDeleted() {
		this.status = UserStatus.DELETED;
		this.nickname = null;
		this.email = null;
		this.onboardingCompleted = false;
	}

	public void changeNickname(String nickname) {
		this.nickname = nickname;
	}

	public void updateEmail(String email) {
		this.email = email;
	}

	public void markOnboarding(boolean completed) {
		this.onboardingCompleted = completed;
	}
}
