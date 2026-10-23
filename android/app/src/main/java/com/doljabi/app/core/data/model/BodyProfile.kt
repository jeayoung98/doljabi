package com.doljabi.app.core.data.model

// 온보딩 기본 정보 (ONB-001). 팔 길이를 모르면 null 로 보내고 서버가 키와 같은 값으로 저장한다
data class BasicBodyProfile(val heightCm: Double, val weightKg: Double, val armSpanCm: Double?)

// 입력 범위 (API 명세 302)
object BodyProfileRange {
    val HEIGHT_CM = 100.0..250.0
    val WEIGHT_KG = 20.0..250.0
    val ARM_SPAN_CM = 100.0..280.0
}
