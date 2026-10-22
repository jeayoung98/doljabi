package com.doljabi.analysis;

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
import org.hibernate.annotations.JdbcTypeCode;
import org.hibernate.type.SqlTypes;

import java.math.BigDecimal;
import java.time.Instant;
import java.util.UUID;

/** analysis_request 테이블: 분석 요청 1건. 재요청마다 새 행, 최신 행이 현재 결과. */
@Entity
@Table(name = "analysis_request")
@Getter
@NoArgsConstructor(access = AccessLevel.PROTECTED)
public class AnalysisRequest {

	@Id
	@GeneratedValue(strategy = GenerationType.IDENTITY)
	private Long id;

	@Column(name = "attempt_id", nullable = false)
	private Long attemptId;

	@Column(name = "user_id", nullable = false)
	private Long userId;

	@Column(name = "request_uuid", nullable = false, columnDefinition = "uuid")
	private UUID requestUuid;

	@Enumerated(EnumType.STRING)
	@Column(nullable = false, length = 12)
	private AnalysisStatus status;

	@Column(name = "window_start_sec", nullable = false, precision = 7, scale = 2)
	private BigDecimal windowStartSec;

	@Column(name = "window_end_sec", nullable = false, precision = 7, scale = 2)
	private BigDecimal windowEndSec;

	@JdbcTypeCode(SqlTypes.JSON)
	@Column(name = "pose_input", columnDefinition = "jsonb")
	private String poseInput;

	@JdbcTypeCode(SqlTypes.JSON)
	@Column(name = "hold_map", columnDefinition = "jsonb")
	private String holdMap;

	@Column(name = "error_code", length = 50)
	private String errorCode;

	@Column(name = "requested_at", nullable = false)
	private Instant requestedAt;

	@Column(name = "completed_at")
	private Instant completedAt;

	public static AnalysisRequest processing(Long attemptId, Long userId, BigDecimal windowStartSec,
			BigDecimal windowEndSec, String poseInput, String holdMap, Instant requestedAt) {
		AnalysisRequest r = new AnalysisRequest();
		r.attemptId = attemptId;
		r.userId = userId;
		r.requestUuid = UUID.randomUUID();
		r.status = AnalysisStatus.PROCESSING;
		r.windowStartSec = windowStartSec;
		r.windowEndSec = windowEndSec;
		r.poseInput = poseInput;
		r.holdMap = holdMap;
		r.requestedAt = requestedAt;
		return r;
	}

	public void complete(Instant completedAt) {
		this.status = AnalysisStatus.COMPLETED;
		this.completedAt = completedAt;
	}

	public void fail(AnalysisStatus status, String errorCode, Instant completedAt) {
		this.status = status;
		this.errorCode = errorCode;
		this.completedAt = completedAt;
	}

	public boolean isInProgress() {
		return status == AnalysisStatus.REQUESTED || status == AnalysisStatus.PROCESSING;
	}
}
