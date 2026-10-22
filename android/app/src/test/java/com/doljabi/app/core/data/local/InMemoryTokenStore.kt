package com.doljabi.app.core.data.local

import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.map

// 테스트용 토큰 저장소. 기기 저장소 대신 메모리에 둔다
class InMemoryTokenStore : TokenStore {
    private val tokens = MutableStateFlow<Pair<String, String>?>(null)

    override val isLoggedIn: Flow<Boolean> = tokens.map { it != null }

    override suspend fun accessToken(): String? = tokens.value?.first

    override suspend fun refreshToken(): String? = tokens.value?.second

    override suspend fun save(accessToken: String, refreshToken: String) {
        tokens.value = accessToken to refreshToken
    }

    override suspend fun clear() {
        tokens.value = null
    }
}
