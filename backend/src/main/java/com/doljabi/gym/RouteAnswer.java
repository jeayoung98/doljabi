package com.doljabi.gym;

import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.Id;
import jakarta.persistence.Table;
import lombok.AccessLevel;
import lombok.Getter;
import lombok.NoArgsConstructor;
import org.hibernate.annotations.JdbcTypeCode;
import org.hibernate.type.SqlTypes;

import java.time.Instant;

/** route_answer 테이블 (problem 1:1, 시드). steps 는 JSON 문자열 그대로 보관한다 (AI 확정 전 임시 스키마). */
@Entity
@Table(name = "route_answer")
@Getter
@NoArgsConstructor(access = AccessLevel.PROTECTED)
public class RouteAnswer {

	@Id
	@Column(name = "problem_id")
	private Long problemId;

	@JdbcTypeCode(SqlTypes.JSON)
	@Column(nullable = false, columnDefinition = "jsonb")
	private String steps;

	@Column(name = "step_count", nullable = false)
	private short stepCount;

	@Column(nullable = false)
	private short version;

	@Column(name = "updated_at", nullable = false)
	private Instant updatedAt;
}
