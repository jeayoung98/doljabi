package com.doljabi.app.core.data.repository

import com.doljabi.app.core.data.local.TokenStore
import com.doljabi.app.core.data.model.BasicBodyProfile
import com.doljabi.app.core.data.model.ConsentAgreement
import com.doljabi.app.core.data.model.LoginResult
import com.doljabi.app.core.data.model.NicknameCheck
import com.doljabi.app.core.data.model.NicknameRule
import com.doljabi.app.core.data.model.NicknameUnavailableReason
import com.doljabi.app.core.data.model.OnboardingStatus
import com.doljabi.app.core.data.model.User
import com.doljabi.app.core.data.model.WithdrawResult
import com.doljabi.app.core.network.ApiException
import com.doljabi.app.core.network.ErrorCode
import java.time.OffsetDateTime
import javax.inject.Inject
import javax.inject.Singleton
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow

// BE API 가 준비되기 전에 쓰는 가짜 저장소 (USE_FAKE_API=true). 앱을 끄면 닉네임 · 동의 · 신체 정보는 처음으로 돌아간다
// 로그인 토큰은 실제 저장소(TokenStore)에 가짜 값을 넣어서, 스플래시 · 로그아웃 흐름도 확인할 수 있게 한다

@Singleton
class FakeAccountState @Inject constructor() {
    var nickname: String? = null
    var consentDone: Boolean = false
    var bodyProfile: BasicBodyProfile? = null

    val onboarding: OnboardingStatus
        get() {
            val nicknameSet = nickname != null
            val bodyProfileDone = bodyProfile != null
            return OnboardingStatus(
                nicknameSet = nicknameSet,
                consentDone = consentDone,
                bodyProfileDone = bodyProfileDone,
                completed = nicknameSet && consentDone && bodyProfileDone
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
            !NicknameRule.PATTERN.matches(trimmed) -> NicknameUnavailableReason.InvalidFormat
            trimmed.lowercase() in TAKEN_NICKNAMES -> NicknameUnavailableReason.Duplicated
            else -> null
        }
        return NicknameCheck(nickname = trimmed, available = reason == null, reason = reason)
    }

    override suspend fun setNickname(nickname: String): Boolean {
        delay(FAKE_DELAY_MS)
        val trimmed = nickname.trim()
        // 서버처럼 저장할 때 한 번 더 검사한다 (API 명세 203)
        if (trimmed.lowercase() in TAKEN_NICKNAMES) {
            throw ApiException.Server(409, ErrorCode.NICKNAME_DUPLICATED, "이미 사용 중인 닉네임입니다.")
        }
        state.nickname = trimmed
        return state.onboarding.completed
    }

    override suspend fun saveConsents(agreement: ConsentAgreement): Boolean {
        delay(FAKE_DELAY_MS)
        state.consentDone = agreement.requiredAgreed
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

        private const val WITHDRAW_GRACE_DAYS = 30L
    }
}

@Singleton
class FakeBodyProfileRepository @Inject constructor(private val state: FakeAccountState) :
    BodyProfileRepository {

    override suspend fun saveBasic(profile: BasicBodyProfile): Boolean {
        delay(FAKE_DELAY_MS)
        state.bodyProfile = profile
        return state.onboarding.completed
    }
}

// 로딩 표시(스피너)를 눈으로 확인할 수 있게 1초 기다린다
private const val FAKE_DELAY_MS = 1_000L
