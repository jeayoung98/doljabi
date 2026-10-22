package com.doljabi.gym;

import jakarta.persistence.Column;
import jakarta.persistence.Entity;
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

/** problem 테이블 (시드). */
@Entity
@Table(name = "problem")
@Getter
@NoArgsConstructor(access = AccessLevel.PROTECTED)
public class Problem {

	@Id
	@GeneratedValue(strategy = GenerationType.IDENTITY)
	private Long id;

	@Column(name = "gym_id", nullable = false)
	private Long gymId;

	@ManyToOne(fetch = FetchType.LAZY)
	@JoinColumn(name = "color_grade_id", nullable = false)
	private GymColorGrade colorGrade;

	@Column(nullable = false, length = 50)
	private String name;

	@Column(name = "wall_section", length = 50)
	private String wallSection;

	@Column(name = "is_active", nullable = false)
	private boolean active;
}
