package com.doljabi.app.core.data.repository

import com.doljabi.app.core.data.local.TokenStore
import com.doljabi.app.core.data.mapper.toModel
import com.doljabi.app.core.data.model.ConsentAgreement
import com.doljabi.app.core.data.model.NicknameCheck
import com.doljabi.app.core.data.model.User
import com.doljabi.app.core.data.model.WithdrawResult
import com.doljabi.app.core.network.api.UserApi
import com.doljabi.app.core.network.apiCall
import com.doljabi.app.core.network.dto.ConsentRequest
import com.doljabi.app.core.network.dto.NicknameRequest
import com.doljabi.app.core.network.requireData
import javax.inject.Inject
import javax.inject.Singleton
import kotlinx.serialization.json.Json

// 내 정보 · 닉네임 · 동의 · 탈퇴. 실패하면 ApiException 을 던진다
interface UserRepository {
    suspend fun getMe(): User

    suspend fun checkNickname(nickname: String): NicknameCheck

    // 저장한 뒤 온보딩이 끝났는지 돌려준다
    suspend fun setNickname(nickname: String): Boolean

    // 약관 · 동의 저장. 저장한 뒤 온보딩이 끝났는지 돌려준다
    suspend fun saveConsents(agreement: ConsentAgreement): Boolean

    // 탈퇴 접수. 30일 안에 다시 로그인하면 복구된다. 기기의 토큰도 지운다
    suspend fun withdraw(): WithdrawResult
}

@Singleton
class UserRepositoryImpl @Inject constructor(
    private val userApi: UserApi,
    private val tokenStore: TokenStore,
    private val json: Json
) : UserRepository {

    override suspend fun getMe(): User = apiCall(json) { userApi.getMe() }.requireData().toModel()

    override suspend fun checkNickname(nickname: String): NicknameCheck =
        apiCall(json) { userApi.checkNickname(nickname) }.requireData().toModel()

    override suspend fun setNickname(nickname: String): Boolean =
        apiCall(json) { userApi.setNickname(NicknameRequest(nickname)) }
            .requireData()
            .onboardingCompleted

    // API 명세(204)는 아직 두 항목이라 개인정보 → bodyInfo, 영상 보관 → videoStorage 로 보낸다
    // 이용약관 · 위치 동의는 BE 가 API 를 고치면 함께 보낸다
    override suspend fun saveConsents(agreement: ConsentAgreement): Boolean = apiCall(json) {
        userApi.saveConsents(
            ConsentRequest(
                version = CONSENT_VERSION,
                bodyInfo = agreement.privacy,
                videoStorage = agreement.videoStorage
            )
        )
    }.requireData().onboardingCompleted

    override suspend fun withdraw(): WithdrawResult {
        val result = apiCall(json) { userApi.withdraw() }.requireData().toModel()
        tokenStore.clear()
        return result
    }

    private companion object {
        // 앱에 넣은 약관 문구 버전 (res/raw/terms_*.txt). 문구를 바꾸면 올린다
        const val CONSENT_VERSION = "2026.10"
    }
}
