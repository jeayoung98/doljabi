package com.doljabi.app.core.data.repository

import com.doljabi.app.core.data.local.TokenStore
import com.doljabi.app.core.data.model.LoginResult
import com.doljabi.app.core.data.model.NicknameCheck
import com.doljabi.app.core.data.model.NicknameUnavailableReason
import com.doljabi.app.core.data.model.OnboardingStatus
import com.doljabi.app.core.data.model.User
import com.doljabi.app.core.data.model.WithdrawResult
import java.time.OffsetDateTime
import javax.inject.Inject
import javax.inject.Singleton
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow

// BE API 가 준비되기 전에 쓰는 가짜 저장소 (USE_FAKE_API=true). 앱을 끄면 닉네임 · 동의는 처음으로 돌아간다
// 로그인 토큰은 실제 저장소(TokenStore)에 가짜 값을 넣어서, 스플래시 · 로그아웃 흐름도 확인할 수 있게 한다

@Singleton
class FakeAccountState @Inject constructor() {
    var nickname: String? = null
    var consentDone: Boolean = false

    // 기본 정보(키 · 몸무게 · 팔 길이)는 신체 정보 API 를 붙일 때 바뀐다. 지금은 닉네임과 같이 끝난 것으로 본다
    val onboarding: OnboardingStatus
        get() {
            val nicknameSet = nickname != null
            return OnboardingStatus(
                nicknameSet = nicknameSet,
                consentDone = consentDone,
                bodyProfileDone = nicknameSet,
                completed = nicknameSet && consentDone
            )
        }
}

@Singleton
class FakeAuthRepository @Inject constructor(
    private val tokenStore: TokenStore,
    private val state: FakeAccountState
) : AuthRepository {

    override val isLoggedIn: Flow<Boolean> = tokenStore.isLoggedIn

    override suspend fun loginWithGoogle(idToken: String): LoginResult {
        delay(FAKE_DELAY_MS)
        tokenStore.save(accessToken = "fake-access", refreshToken = "fake-refresh")
        return LoginResult(
            isNewUser = state.nickname == null,
            restored = false,
            onboarding = state.onboarding
        )
    }

    override suspend fun logout() {
        tokenStore.clear()
    }
}

@Singleton
class FakeUserRepository @Inject constructor(
    private val tokenStore: TokenStore,
    private val state: FakeAccountState
) : UserRepository {

    override suspend fun getMe(): User {
        delay(FAKE_DELAY_MS)
        return User(
            id = 1L,
            nickname = state.nickname,
            email = "fake@doljabi.app",
            onboarding = state.onboarding,
            createdAt = OffsetDateTime.now()
        )
    }

    override suspend fun checkNickname(nickname: String): NicknameCheck {
        delay(FAKE_DELAY_MS)
        val trimmed = nickname.trim()
        val reason = when {
            !NICKNAME_FORMAT.matches(trimmed) -> NicknameUnavailableReason.InvalidFormat
            trimmed.lowercase() in TAKEN_NICKNAMES -> NicknameUnavailableReason.Duplicated
            else -> null
        }
        return NicknameCheck(nickname = trimmed, available = reason == null, reason = reason)
    }

    override suspend fun setNickname(nickname: String): Boolean {
        delay(FAKE_DELAY_MS)
        state.nickname = nickname.trim()
        return state.onboarding.completed
    }

    override suspend fun saveConsents(version: String): Boolean {
        delay(FAKE_DELAY_MS)
        state.consentDone = true
        return state.onboarding.completed
    }

    override suspend fun withdraw(): WithdrawResult {
        delay(FAKE_DELAY_MS)
        tokenStore.clear()
        val now = OffsetDateTime.now()
        return WithdrawResult(
            requestedAt = now,
            scheduledDeleteAt = now.plusDays(WITHDRAW_GRACE_DAYS)
        )
    }

    companion object {
        // 이미 쓰는 닉네임이라고 답하는 값 (화면 확인용)
        val TAKEN_NICKNAMES = setOf("돌잡이", "admin")

        // 닉네임 형식은 BE 명세(닉네임 등록 API)가 정해지면 맞춘다. 지금은 한글 · 영문 · 숫자 2~10자
        val NICKNAME_FORMAT = Regex("^[가-힣a-zA-Z0-9]{2,10}$")
        private const val WITHDRAW_GRACE_DAYS = 30L
    }
}

// 로딩 표시(스피너)를 눈으로 확인할 수 있게 1초 기다린다
private const val FAKE_DELAY_MS = 1_000L
