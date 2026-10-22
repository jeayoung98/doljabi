package com.doljabi.bodyprofile;

import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.EnumType;
import jakarta.persistence.Enumerated;
import jakarta.persistence.Id;
import jakarta.persistence.Table;
import lombok.AccessLevel;
import lombok.Getter;
import lombok.NoArgsConstructor;
import org.hibernate.annotations.CreationTimestamp;
import org.hibernate.annotations.JdbcTypeCode;
import org.hibernate.annotations.UpdateTimestamp;
import org.hibernate.type.SqlTypes;

import java.math.BigDecimal;
import java.time.Instant;

/** body_profile 테이블 (users 1:1). PK 가 곧 user_id 다. */
@Entity
@Table(name = "body_profile")
@Getter
@NoArgsConstructor(access = AccessLevel.PROTECTED)
public class BodyProfile {

	@Id
	@Column(name = "user_id")
	private Long userId;

	@Column(name = "height_cm", nullable = false, precision = 4, scale = 1)
	private BigDecimal heightCm;

	@Column(name = "weight_kg", nullable = false, precision = 4, scale = 1)
	private BigDecimal weightKg;

	@Column(name = "arm_span_cm", nullable = false, precision = 4, scale = 1)
	private BigDecimal armSpanCm;

	@Column(name = "arm_span_estimated", nullable = false)
	private boolean armSpanEstimated;

	@Column(name = "grip_strength_kg", precision = 4, scale = 1)
	private BigDecimal gripStrengthKg;

	private Short age;

	@Enumerated(EnumType.STRING)
	@Column(length = 10)
	private Gender gender;

	@Column(name = "tpose_image_key", length = 255)
	private String tposeImageKey;

	@Column(name = "tpose_uploaded_at")
	private Instant tposeUploadedAt;

	/** AI 가 T자 사진에서 실측한 분절 길이. 형식은 AI 확정 후 고정. */
	@JdbcTypeCode(SqlTypes.JSON)
	@Column(name = "segment_lengths", columnDefinition = "jsonb")
	private String segmentLengths;

	@CreationTimestamp
	@Column(name = "created_at", nullable = false, updatable = false)
	private Instant createdAt;

	@UpdateTimestamp
	@Column(name = "updated_at", nullable = false)
	private Instant updatedAt;

	public static BodyProfile create(Long userId) {
		BodyProfile p = new BodyProfile();
		p.userId = userId;
		return p;
	}

	/** T자 사진 등록·교체. 이전 키를 돌려준다 (커밋 뒤 S3 삭제용). 사진이 바뀌면 분절 길이는 비운다 (명세 304). */
	public String replaceTpose(String imageKey, Instant uploadedAt) {
		String previous = this.tposeImageKey;
		this.tposeImageKey = imageKey;
		this.tposeUploadedAt = uploadedAt;
		this.segmentLengths = null;
		return previous;
	}

	/** PUT: 본문이 프로필 전체를 대신한다. T자 사진 컬럼은 건드리지 않는다. */
	public void replace(BigDecimal heightCm, BigDecimal weightKg, BigDecimal armSpanCm, boolean armSpanEstimated,
			BigDecimal gripStrengthKg, Short age, Gender gender) {
		this.heightCm = heightCm;
		this.weightKg = weightKg;
		this.armSpanCm = armSpanCm;
		this.armSpanEstimated = armSpanEstimated;
		this.gripStrengthKg = gripStrengthKg;
		this.age = age;
		this.gender = gender;
	}
}
