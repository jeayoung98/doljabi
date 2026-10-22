package com.doljabi.app.core.network.dto

import kotlinx.serialization.Serializable

// /api/v1 공통 응답 (Notion API 명세서 "공통 명세"). 성공이면 data, 실패면 error 가 온다
@Serializable
data class ApiResponse<T>(
    val statusCode: Int,
    val message: String,
    val data: T? = null,
    val error: ApiErrorBody? = null
)

@Serializable
data class ApiErrorBody(val code: String)

// 실패 응답을 읽을 때 쓴다. data 타입을 모르므로 data 는 받지 않는다
@Serializable
data class ApiErrorResponse(
    val statusCode: Int,
    val message: String,
    val error: ApiErrorBody? = null
)

// 목록 API 의 data. page 는 0부터, size 기본 20 최대 50
@Serializable
data class PageResponse<T>(
    val content: List<T>,
    val page: Int,
    val size: Int,
    val totalElements: Long,
    val hasNext: Boolean
)
