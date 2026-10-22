package com.doljabi.app.core.network.api

import com.doljabi.app.core.network.dto.ApiResponse
import com.doljabi.app.core.network.dto.TokenRefreshRequest
import com.doljabi.app.core.network.dto.TokenRefreshResponse
import retrofit2.Call
import retrofit2.http.Body
import retrofit2.http.POST

// 토큰 재발급 (102). TokenAuthenticator 가 OkHttp 스레드에서 바로 부르므로 suspend 가 아닌 Call 로 둔다
// 인증 헤더 · 재발급 처리가 없는 OkHttpClient 로 만든다 (NetworkModule)
interface TokenRefreshApi {
    @POST("auth/refresh")
    fun refresh(@Body body: TokenRefreshRequest): Call<ApiResponse<TokenRefreshResponse>>
}
