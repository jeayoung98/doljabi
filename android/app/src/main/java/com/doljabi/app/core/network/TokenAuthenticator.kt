package com.doljabi.app.core.network

import com.doljabi.app.core.data.local.TokenStore
import com.doljabi.app.core.network.api.TokenRefreshApi
import com.doljabi.app.core.network.dto.TokenRefreshRequest
import java.io.IOException
import javax.inject.Inject
import javax.inject.Singleton
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.Json
import okhttp3.Authenticator
import okhttp3.Request
import okhttp3.Response
import okhttp3.Route

// 401 을 받았을 때 처리 (공통 명세)
// - TOKEN_EXPIRED: Refresh 토큰으로 재발급하고 같은 요청을 한 번 더 보낸다
// - 그 밖의 401 (UNAUTHORIZED, 재발급 실패): 토큰을 지우고 로그인이 풀렸다고 알린다
@Singleton
class TokenAuthenticator @Inject constructor(
    private val tokenStore: TokenStore,
    private val tokenRefreshApi: TokenRefreshApi,
    private val sessionEvents: AuthSessionEvents,
    private val json: Json
) : Authenticator {

    override fun authenticate(route: Route?, response: Response): Request? {
        val sentToken = response.request.header(AUTHORIZATION)?.removePrefix(BEARER) ?: return null
        // 재발급한 토큰으로도 401 이면 더 시도하지 않는다
        if (response.priorResponse != null) return expire()

        val code = parseErrorResponse(json, response.peekBody(MAX_ERROR_BODY).string())?.error?.code
        if (code != ErrorCode.TOKEN_EXPIRED) return expire()

        // 여러 요청이 동시에 만료되면 한 번만 재발급한다
        synchronized(this) {
            val current = runBlocking { tokenStore.accessToken() }
            if (current != null && current != sentToken) {
                return response.request.withToken(current)
            }
            val refreshToken = runBlocking { tokenStore.refreshToken() } ?: return expire()
            val newTokens = try {
                tokenRefreshApi.refresh(TokenRefreshRequest(refreshToken)).execute().body()?.data
            } catch (e: IOException) {
                // 인터넷 문제는 로그아웃시키지 않고 이번 요청만 실패시킨다
                return null
            } ?: return expire()
            runBlocking { tokenStore.save(newTokens.accessToken, newTokens.refreshToken) }
            return response.request.withToken(newTokens.accessToken)
        }
    }

    private fun expire(): Request? {
        runBlocking { tokenStore.clear() }
        sessionEvents.notifySessionExpired()
        return null
    }

    private fun Request.withToken(token: String): Request =
        newBuilder().header(AUTHORIZATION, "$BEARER$token").build()

    private companion object {
        const val MAX_ERROR_BODY = 4096L
    }
}
