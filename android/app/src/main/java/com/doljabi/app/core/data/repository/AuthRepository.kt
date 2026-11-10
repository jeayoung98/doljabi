package com.doljabi.app.core.data.repository

import com.doljabi.app.core.data.local.TokenStore
import com.doljabi.app.core.data.mapper.toModel
import com.doljabi.app.core.data.model.LoginResult
import com.doljabi.app.core.network.ApiException
import com.doljabi.app.core.network.api.AuthApi
import com.doljabi.app.core.network.apiCall
import com.doljabi.app.core.network.dto.GoogleLoginRequest
import com.doljabi.app.core.network.requireData
import javax.inject.Inject
import javax.inject.Singleton
import kotlinx.coroutines.flow.Flow
import kotlinx.serialization.json.Json

// 로그인 · 로그아웃. 실패하면 ApiException 을 던진다
interface AuthRepository {
    val isLoggedIn: Flow<Boolean>

    // Google Sign-In 으로 받은 ID 토큰으로 로그인 (처음이면 자동 가입)
    suspend fun loginWithGoogle(idToken: String): LoginResult

    // 서버 로그아웃이 실패해도 기기의 토큰은 지운다
    suspend fun logout()
}

@Singleton
class AuthRepositoryImpl @Inject constructor(
    private val authApi: AuthApi,
    private val tokenStore: TokenStore,
    private val json: Json
) : AuthRepository {

    override val isLoggedIn: Flow<Boolean> = tokenStore.isLoggedIn

    override suspend fun loginWithGoogle(idToken: String): LoginResult {
        val data = apiCall(json) { authApi.loginWithGoogle(GoogleLoginRequest(idToken)) }
            .requireData()
        tokenStore.save(data.accessToken, data.refreshToken)
        return data.toModel()
    }

    override suspend fun logout() {
        try {
            apiCall(json) { authApi.logout() }
        } catch (e: ApiException) {
            // 서버에 닿지 못해도 로그아웃은 진행한다. Refresh 토큰은 14일 뒤 서버에서 만료된다
        } finally {
            tokenStore.clear()
        }
    }
}
