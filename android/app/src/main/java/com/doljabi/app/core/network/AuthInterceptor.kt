package com.doljabi.app.core.network

import com.doljabi.app.core.data.local.TokenStore
import javax.inject.Inject
import kotlinx.coroutines.runBlocking
import okhttp3.Interceptor
import okhttp3.Response

// 로그인이 필요 없는 API 에 붙이는 표시. 이 헤더가 있으면 토큰을 붙이지 않고 헤더도 지운다
const val NO_AUTH_HEADER = "No-Auth: true"
private const val NO_AUTH_NAME = "No-Auth"

// 요청마다 Authorization: Bearer {accessToken} 을 붙인다 (공통 명세 인증 정책)
class AuthInterceptor @Inject constructor(private val tokenStore: TokenStore) : Interceptor {
    override fun intercept(chain: Interceptor.Chain): Response {
        val request = chain.request()
        if (request.header(NO_AUTH_NAME) != null) {
            return chain.proceed(request.newBuilder().removeHeader(NO_AUTH_NAME).build())
        }
        // OkHttp 작업 스레드에서 돌아서 runBlocking 으로 읽어도 화면을 막지 않는다
        val accessToken = runBlocking { tokenStore.accessToken() }
            ?: return chain.proceed(request)
        return chain.proceed(
            request.newBuilder().header(AUTHORIZATION, "$BEARER$accessToken").build()
        )
    }
}

internal const val AUTHORIZATION = "Authorization"
internal const val BEARER = "Bearer "
