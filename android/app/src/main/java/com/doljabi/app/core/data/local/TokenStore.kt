package com.doljabi.app.core.data.local

import kotlinx.coroutines.flow.Flow

// 서버가 준 Access · Refresh 토큰을 기기에 저장하는 곳
interface TokenStore {
    // 로그인되어 있는지 (Refresh 토큰이 있는지)
    val isLoggedIn: Flow<Boolean>

    suspend fun accessToken(): String?

    suspend fun refreshToken(): String?

    suspend fun save(accessToken: String, refreshToken: String)

    suspend fun clear()
}
