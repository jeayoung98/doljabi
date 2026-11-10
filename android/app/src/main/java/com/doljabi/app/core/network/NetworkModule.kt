package com.doljabi.app.core.network

import com.doljabi.app.BuildConfig
import com.doljabi.app.core.network.api.AuthApi
import com.doljabi.app.core.network.api.BodyProfileApi
import com.doljabi.app.core.network.api.TokenRefreshApi
import com.doljabi.app.core.network.api.UserApi
import dagger.Module
import dagger.Provides
import dagger.hilt.InstallIn
import dagger.hilt.components.SingletonComponent
import java.util.concurrent.TimeUnit
import javax.inject.Qualifier
import javax.inject.Singleton
import kotlinx.serialization.json.Json
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.logging.HttpLoggingInterceptor
import retrofit2.Retrofit
import retrofit2.converter.kotlinx.serialization.asConverterFactory

// 인증 헤더와 재발급 처리가 붙은 클라이언트 (일반 API 용)
@Qualifier
@Retention(AnnotationRetention.BINARY)
annotation class AuthClient

// 아무것도 붙지 않은 클라이언트 (토큰 재발급 API 용. 재발급 중에 다시 재발급하지 않도록)
@Qualifier
@Retention(AnnotationRetention.BINARY)
annotation class PlainClient

@Module
@InstallIn(SingletonComponent::class)
object NetworkModule {

    // 서버 주소는 루트까지만 있고(README 빌드 변형) BE 경로가 /api/v1/... 이라 여기서 붙인다
    // prod 주소가 아직 비어 있어서, 비어 있으면 앱이 죽지 않도록 닿지 않는 주소를 쓴다
    private val baseUrl: String =
        BuildConfig.API_BASE_URL.ifEmpty { "https://api.invalid/" } + "api/v1/"

    private const val TIMEOUT_SECONDS = 15L

    @Provides
    @Singleton
    fun provideJson(): Json = Json {
        ignoreUnknownKeys = true
        explicitNulls = false
        coerceInputValues = true
    }

    @Provides
    @Singleton
    @PlainClient
    fun providePlainOkHttpClient(): OkHttpClient = baseClientBuilder().build()

    @Provides
    @Singleton
    @AuthClient
    fun provideAuthOkHttpClient(
        authInterceptor: AuthInterceptor,
        tokenAuthenticator: TokenAuthenticator
    ): OkHttpClient = baseClientBuilder()
        .addInterceptor(authInterceptor)
        .authenticator(tokenAuthenticator)
        .build()

    @Provides
    @Singleton
    fun provideTokenRefreshApi(@PlainClient client: OkHttpClient, json: Json): TokenRefreshApi =
        retrofit(client, json).create(TokenRefreshApi::class.java)

    @Provides
    @Singleton
    fun provideAuthApi(@AuthClient client: OkHttpClient, json: Json): AuthApi =
        retrofit(client, json).create(AuthApi::class.java)

    @Provides
    @Singleton
    fun provideUserApi(@AuthClient client: OkHttpClient, json: Json): UserApi =
        retrofit(client, json).create(UserApi::class.java)

    @Provides
    @Singleton
    fun provideBodyProfileApi(@AuthClient client: OkHttpClient, json: Json): BodyProfileApi =
        retrofit(client, json).create(BodyProfileApi::class.java)

    private fun retrofit(client: OkHttpClient, json: Json): Retrofit = Retrofit.Builder()
        .baseUrl(baseUrl)
        .client(client)
        .addConverterFactory(json.asConverterFactory("application/json".toMediaType()))
        .build()

    // 디버그 빌드만 요청 줄(메서드 · 주소 · 상태 코드)을 로그로 남긴다
    // 본문과 헤더는 토큰이 들어 있어서 남기지 않는다
    private fun baseClientBuilder(): OkHttpClient.Builder = OkHttpClient.Builder()
        .connectTimeout(TIMEOUT_SECONDS, TimeUnit.SECONDS)
        .readTimeout(TIMEOUT_SECONDS, TimeUnit.SECONDS)
        .apply {
            if (BuildConfig.DEBUG) {
                addInterceptor(
                    HttpLoggingInterceptor().apply { level = HttpLoggingInterceptor.Level.BASIC }
                )
            }
        }
}
