package com.doljabi.gym;

import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.GeneratedValue;
import jakarta.persistence.GenerationType;
import jakarta.persistence.Id;
import jakarta.persistence.Table;
import lombok.AccessLevel;
import lombok.Getter;
import lombok.NoArgsConstructor;
import org.hibernate.annotations.JdbcTypeCode;
import org.hibernate.type.SqlTypes;

/** gym_color_grade 테이블: 암장별 색 → V등급 환산표 (시드). */
@Entity
@Table(name = "gym_color_grade")
@Getter
@NoArgsConstructor(access = AccessLevel.PROTECTED)
public class GymColorGrade {

	@Id
	@GeneratedValue(strategy = GenerationType.IDENTITY)
	private Long id;

	@Column(name = "gym_id", nullable = false)
	private Long gymId;

	@Column(name = "color_name", nullable = false, length = 30)
	private String colorName;

	@JdbcTypeCode(SqlTypes.CHAR)   // DB 는 CHAR(7). 타입 코드를 맞춰야 ddl-auto=validate 를 통과한다
	@Column(name = "color_hex", nullable = false, length = 7)
	private String colorHex;

	@Column(name = "v_grade", nullable = false)
	private short vGrade;

	@Column(name = "sort_order", nullable = false)
	private short sortOrder;
}
