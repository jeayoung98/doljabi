package com.doljabi.analysis;

import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.Id;
import jakarta.persistence.Table;
import lombok.AccessLevel;
import lombok.Getter;
import lombok.NoArgsConstructor;
import org.hibernate.annotations.CreationTimestamp;
import org.hibernate.annotations.JdbcTypeCode;
import org.hibernate.type.SqlTypes;

import java.math.BigDecimal;
import java.time.Instant;

/** analysis_result 테이블 (analysis_request 1:1). AI 응답 원문은 raw_response 에 그대로 보존한다. */
@Entity
@Table(name = "analysis_result")
@Getter
@NoArgsConstructor(access = AccessLevel.PROTECTED)
public class AnalysisResult {

	@Id
	@Column(name = "analysis_request_id")
	private Long analysisRequestId;

	@Column(name = "stuck_at_sec", nullable = false, precision = 7, scale = 2)
	private BigDecimal stuckAtSec;

	@JdbcTypeCode(SqlTypes.JSON)
	@Column(nullable = false, columnDefinition = "jsonb")
	private String causes;

	@JdbcTypeCode(SqlTypes.JSON)
	@Column(name = "recommended_pose", nullable = false, columnDefinition = "jsonb")
	private String recommendedPose;

	@JdbcTypeCode(SqlTypes.JSON)
	@Column(name = "reach_range", columnDefinition = "jsonb")
	private String reachRange;

	@Column(nullable = false, length = 200)
	private String summary;

	@JdbcTypeCode(SqlTypes.JSON)
	@Column(name = "raw_response", nullable = false, columnDefinition = "jsonb")
	private String rawResponse;

	@CreationTimestamp
	@Column(name = "created_at", nullable = false, updatable = false)
	private Instant createdAt;

	public static AnalysisResult of(Long analysisRequestId, BigDecimal stuckAtSec, String causes,
			String recommendedPose, String reachRange, String summary, String rawResponse) {
		AnalysisResult r = new AnalysisResult();
		r.analysisRequestId = analysisRequestId;
		r.stuckAtSec = stuckAtSec;
		r.causes = causes;
		r.recommendedPose = recommendedPose;
		r.reachRange = reachRange;
		r.summary = summary;
		r.rawResponse = rawResponse;
		return r;
	}
}
