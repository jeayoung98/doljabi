package com.doljabi.app.core.data.di

import com.doljabi.app.BuildConfig
import com.doljabi.app.core.data.local.DataStoreTokenStore
import com.doljabi.app.core.data.local.TokenStore
import com.doljabi.app.core.data.repository.AuthRepository
import com.doljabi.app.core.data.repository.AuthRepositoryImpl
import com.doljabi.app.core.data.repository.BodyProfileRepository
import com.doljabi.app.core.data.repository.BodyProfileRepositoryImpl
import com.doljabi.app.core.data.repository.FakeAuthRepository
import com.doljabi.app.core.data.repository.FakeBodyProfileRepository
import com.doljabi.app.core.data.repository.FakeUserRepository
import com.doljabi.app.core.data.repository.UserRepository
import com.doljabi.app.core.data.repository.UserRepositoryImpl
import dagger.Module
import dagger.Provides
import dagger.hilt.InstallIn
import dagger.hilt.components.SingletonComponent
import javax.inject.Provider
import javax.inject.Singleton

// 실제 서버 · 가짜 데이터 중 무엇을 쓸지 고른다. dev 빌드는 local.properties 의 USE_FAKE_API (기본 true)
@Module
@InstallIn(SingletonComponent::class)
object RepositoryModule {

    @Provides
    @Singleton
    fun provideTokenStore(store: DataStoreTokenStore): TokenStore = store

    @Provides
    @Singleton
    fun provideAuthRepository(
        real: Provider<AuthRepositoryImpl>,
        fake: Provider<FakeAuthRepository>
    ): AuthRepository = if (BuildConfig.USE_FAKE_API) fake.get() else real.get()

    @Provides
    @Singleton
    fun provideUserRepository(
        real: Provider<UserRepositoryImpl>,
        fake: Provider<FakeUserRepository>
    ): UserRepository = if (BuildConfig.USE_FAKE_API) fake.get() else real.get()

    @Provides
    @Singleton
    fun provideBodyProfileRepository(
        real: Provider<BodyProfileRepositoryImpl>,
        fake: Provider<FakeBodyProfileRepository>
    ): BodyProfileRepository = if (BuildConfig.USE_FAKE_API) fake.get() else real.get()
}
