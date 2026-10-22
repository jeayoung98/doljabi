package com.doljabi.app.core.network

import com.doljabi.app.core.network.dto.ApiResponse
import java.io.IOException
import kotlinx.coroutines.test.runTest
import kotlinx.serialization.json.Json
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.ResponseBody.Companion.toResponseBody
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import retrofit2.HttpException
import retrofit2.Response

class ApiCallTest {
    private val json = Json { ignoreUnknownKeys = true }

    @Test
    fun `성공 응답은 data 를 돌려준다`() = runTest {
        val result = apiCall(json) { ApiResponse(statusCode = 200, message = "ok", data = "돌잡이") }

        assertEquals("돌잡이", result.requireData())
    }

    @Test
    fun `오류 응답은 본문의 오류 코드와 메시지로 Server 예외가 된다`() = runTest {
        val body = """
            {"statusCode":401,"message":"로그인이 만료되었습니다.","error":{"code":"TOKEN_EXPIRED"}}
        """.trimIndent()

        val e = captureApiException { throw httpException(401, body) }

        assertTrue(e is ApiException.Server)
        e as ApiException.Server
        assertEquals(401, e.status)
        assertEquals(ErrorCode.TOKEN_EXPIRED, e.code)
        assertEquals("로그인이 만료되었습니다.", e.message)
    }

    @Test
    fun `오류 본문이 명세 모양이 아니면 UNKNOWN 이 된다`() = runTest {
        val e = captureApiException { throw httpException(500, "<html>error</html>") }

        assertEquals(ErrorCode.UNKNOWN, (e as ApiException.Server).code)
    }

    @Test
    fun `연결 실패는 Network 예외가 된다`() = runTest {
        val e = captureApiException { throw IOException("timeout") }

        assertTrue(e is ApiException.Network)
    }

    @Test
    fun `data 가 없는데 requireData 를 부르면 InvalidResponse 예외가 된다`() {
        val response = ApiResponse<String>(statusCode = 200, message = "ok", data = null)

        try {
            response.requireData()
            fail("예외가 나야 한다")
        } catch (e: ApiException) {
            assertTrue(e is ApiException.InvalidResponse)
        }
    }

    private suspend fun captureApiException(
        block: suspend () -> ApiResponse<String>
    ): ApiException {
        try {
            apiCall(json, block)
        } catch (e: ApiException) {
            return e
        }
        throw AssertionError("ApiException 이 나야 한다")
    }

    private fun httpException(code: Int, body: String) = HttpException(
        Response.error<Any>(code, body.toResponseBody("application/json".toMediaType()))
    )
}
