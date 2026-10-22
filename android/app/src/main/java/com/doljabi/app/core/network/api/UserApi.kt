package com.doljabi.app.core.network.api

import com.doljabi.app.core.network.dto.ApiResponse
import com.doljabi.app.core.network.dto.ConsentRequest
import com.doljabi.app.core.network.dto.ConsentResponse
import com.doljabi.app.core.network.dto.NicknameCheckResponse
import com.doljabi.app.core.network.dto.NicknameRequest
import com.doljabi.app.core.network.dto.NicknameResponse
import com.doljabi.app.core.network.dto.UserMeResponse
import com.doljabi.app.core.network.dto.WithdrawResponse
import retrofit2.http.Body
import retrofit2.http.DELETE
import retrofit2.http.GET
import retrofit2.http.POST
import retrofit2.http.PUT
import retrofit2.http.Query

// 회원 API (Notion API 명세서 201 ~ 205)
interface UserApi {
    @GET("users/me")
    suspend fun getMe(): ApiResponse<UserMeResponse>

    @GET("users/nickname/check")
    suspend fun checkNickname(
        @Query("nickname") nickname: String
    ): ApiResponse<NicknameCheckResponse>

    @PUT("users/me/nickname")
    suspend fun setNickname(@Body body: NicknameRequest): ApiResponse<NicknameResponse>

    @POST("users/me/consents")
    suspend fun saveConsents(@Body body: ConsentRequest): ApiResponse<ConsentResponse>

    @DELETE("users/me")
    suspend fun withdraw(): ApiResponse<WithdrawResponse>
}
