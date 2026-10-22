package com.doljabi.attempt;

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

import java.math.BigDecimal;
import java.time.Instant;

/** video 테이블 (attempt 1:1). 서버는 S3 키만 가진다. PENDING → UPLOADED → DELETED. */
@Entity
@Table(name = "video")
@Getter
@NoArgsConstructor(access = AccessLevel.PROTECTED)
public class Video {

	@Id
	@GeneratedValue(strategy = GenerationType.IDENTITY)
	private Long id;

	@Column(name = "attempt_id", nullable = false)
	private Long attemptId;

	@Column(name = "user_id", nullable = false)
	private Long userId;

	@Column(name = "s3_key", nullable = false, length = 512)
	private String s3Key;

	@Column(name = "content_type", nullable = false, length = 50)
	private String contentType;

	@Column(name = "size_bytes")
	private Long sizeBytes;

	@Column(name = "duration_sec", precision = 7, scale = 2)
	private BigDecimal durationSec;

	@Enumerated(EnumType.STRING)
	@Column(nullable = false, length = 10)
	private VideoStatus status;

	@Column(nullable = false)
	private boolean watermarked;

	@Column(name = "uploaded_at")
	private Instant uploadedAt;

	@Column(name = "deleted_at")
	private Instant deletedAt;

	public static Video pending(Long attemptId, Long userId, String s3Key, String contentType, Long sizeBytes) {
		Video v = new Video();
		v.attemptId = attemptId;
		v.userId = userId;
		v.s3Key = s3Key;
		v.contentType = contentType;
		v.sizeBytes = sizeBytes;
		v.status = VideoStatus.PENDING;
		v.watermarked = false;
		return v;
	}

	/** 업로드 완료 보고: S3 에서 확인한 크기로 덮어쓴다. */
	public void markUploaded(long sizeBytes, BigDecimal durationSec, boolean watermarked, Instant uploadedAt) {
		this.status = VideoStatus.UPLOADED;
		this.sizeBytes = sizeBytes;
		this.durationSec = durationSec;
		this.watermarked = watermarked;
		this.uploadedAt = uploadedAt;
	}
}
