package com.doljabi.app.core.network.api

import com.doljabi.app.core.network.dto.ApiResponse
import com.doljabi.app.core.network.dto.BodyProfileRequest
import com.doljabi.app.core.network.dto.BodyProfileResponse
import retrofit2.http.Body
import retrofit2.http.PUT

// 신체 프로필 API (Notion API 명세서 301 ~ 304). 조회(301)와 T자 사진(303 · 304)은 쓰는 화면을 만들 때 추가한다
interface BodyProfileApi {
    @PUT("users/me/body-profile")
    suspend fun saveBodyProfile(@Body body: BodyProfileRequest): ApiResponse<BodyProfileResponse>
}
