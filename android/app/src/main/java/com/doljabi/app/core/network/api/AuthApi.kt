package com.doljabi.app.core.network.api

import com.doljabi.app.core.network.NO_AUTH_HEADER
import com.doljabi.app.core.network.dto.ApiResponse
import com.doljabi.app.core.network.dto.GoogleLoginRequest
import com.doljabi.app.core.network.dto.GoogleLoginResponse
import retrofit2.http.Body
import retrofit2.http.Headers
import retrofit2.http.POST

// 계정 API (Notion API 명세서 101 ~ 103). 재발급(102)은 TokenRefreshApi 에 따로 있다
interface AuthApi {
    @Headers(NO_AUTH_HEADER)
    @POST("auth/google")
    suspend fun loginWithGoogle(@Body body: GoogleLoginRequest): ApiResponse<GoogleLoginResponse>

    @POST("auth/logout")
    suspend fun logout(): ApiResponse<Unit>
}
