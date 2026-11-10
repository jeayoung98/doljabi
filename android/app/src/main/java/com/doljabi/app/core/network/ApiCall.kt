package com.doljabi.app.core.network

import com.doljabi.app.core.network.dto.ApiErrorResponse
import com.doljabi.app.core.network.dto.ApiResponse
import java.io.IOException
import kotlinx.serialization.SerializationException
import kotlinx.serialization.json.Json
import retrofit2.HttpException

// Retrofit 호출을 감싸서 공통 응답을 벗기고, 실패를 ApiException 으로 바꾼다
// 사용: apiCall(json) { userApi.getMe() }.requireData()
suspend fun <T> apiCall(json: Json, block: suspend () -> ApiResponse<T>): ApiResponse<T> = try {
    block()
} catch (e: HttpException) {
    throw e.toApiException(json)
} catch (e: IOException) {
    throw ApiException.Network(e)
} catch (e: SerializationException) {
    throw ApiException.InvalidResponse(e.message ?: "응답을 읽지 못했어요")
}

// data 가 꼭 있어야 하는 API 에서 쓴다
fun <T> ApiResponse<T>.requireData(): T =
    data ?: throw ApiException.InvalidResponse("응답에 data 가 없어요: $message")

fun HttpException.toApiException(json: Json): ApiException.Server {
    val body = response()?.errorBody()?.string()
    val parsed = body?.let { parseErrorResponse(json, it) }
    return ApiException.Server(
        status = code(),
        code = parsed?.error?.code ?: ErrorCode.UNKNOWN,
        message = parsed?.message ?: message()
    )
}

fun parseErrorResponse(json: Json, body: String): ApiErrorResponse? = try {
    json.decodeFromString(ApiErrorResponse.serializer(), body)
} catch (e: SerializationException) {
    null
} catch (e: IllegalArgumentException) {
    null
}
