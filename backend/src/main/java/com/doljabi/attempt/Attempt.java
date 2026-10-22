package com.doljabi.attempt;

import com.doljabi.gym.Gym;
import com.doljabi.gym.GymColorGrade;
import com.doljabi.gym.Problem;
import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.EnumType;
import jakarta.persistence.Enumerated;
import jakarta.persistence.FetchType;
import jakarta.persistence.GeneratedValue;
import jakarta.persistence.GenerationType;
import jakarta.persistence.Id;
import jakarta.persistence.JoinColumn;
import jakarta.persistence.ManyToOne;
import jakarta.persistence.Table;
import lombok.AccessLevel;
import lombok.Getter;
import lombok.NoArgsConstructor;
import org.hibernate.annotations.CreationTimestamp;

import java.math.BigDecimal;
import java.time.Instant;

/** attempt 테이블: 녹화 1건 = 시도 1건. */
@Entity
@Table(name = "attempt")
@Getter
@NoArgsConstructor(access = AccessLevel.PROTECTED)
public class Attempt {

	@Id
	@GeneratedValue(strategy = GenerationType.IDENTITY)
	private Long id;

	@Column(name = "user_id", nullable = false)
	private Long userId;

	@ManyToOne(fetch = FetchType.LAZY)
	@JoinColumn(name = "gym_id", nullable = false)
	private Gym gym;

	@ManyToOne(fetch = FetchType.LAZY)
	@JoinColumn(name = "color_grade_id", nullable = false)
	private GymColorGrade colorGrade;

	@ManyToOne(fetch = FetchType.LAZY)
	@JoinColumn(name = "problem_id")
	private Problem problem;

	@Enumerated(EnumType.STRING)
	@Column(nullable = false, length = 10)
	private AttemptMode mode;

	@Enumerated(EnumType.STRING)
	@Column(nullable = false, length = 10)
	private AttemptSource source;

	@Enumerated(EnumType.STRING)
	@Column(nullable = false, length = 10)
	private AttemptResult result;

	@Column(name = "recorded_at", nullable = false)
	private Instant recordedAt;

	@Column(name = "duration_sec", nullable = false, precision = 7, scale = 2)
	private BigDecimal durationSec;

	@Column(name = "topped_at_sec", precision = 7, scale = 2)
	private BigDecimal toppedAtSec;

	@Column(name = "marker_at_sec", precision = 7, scale = 2)
	private BigDecimal markerAtSec;

	@Enumerated(EnumType.STRING)
	@Column(name = "marker_source", nullable = false, length = 10)
	private MarkerSource markerSource;

	@CreationTimestamp
	@Column(name = "created_at", nullable = false, updatable = false)
	private Instant createdAt;

	public static Attempt create(Long userId, Gym gym, GymColorGrade colorGrade, Problem problem,
			AttemptMode mode, AttemptSource source, AttemptResult result, Instant recordedAt,
			BigDecimal durationSec, BigDecimal toppedAtSec, BigDecimal markerAtSec, MarkerSource markerSource) {
		Attempt a = new Attempt();
		a.userId = userId;
		a.gym = gym;
		a.colorGrade = colorGrade;
		a.problem = problem;
		a.mode = mode;
		a.source = source;
		a.result = result;
		a.recordedAt = recordedAt;
		a.durationSec = durationSec;
		a.toppedAtSec = toppedAtSec;
		a.markerAtSec = markerAtSec;
		a.markerSource = markerSource;
		return a;
	}

	/** 리더보드 집계 대상: 앱 촬영 완등만 (P-27) */
	public boolean countsForLeaderboard() {
		return result == AttemptResult.TOPPED && source == AttemptSource.APP;
	}
}
