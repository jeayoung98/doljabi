package com.doljabi.app.core.data.repository

import com.doljabi.app.core.data.model.BasicBodyProfile
import com.doljabi.app.core.network.api.BodyProfileApi
import com.doljabi.app.core.network.apiCall
import com.doljabi.app.core.network.dto.BodyProfileRequest
import com.doljabi.app.core.network.requireData
import javax.inject.Inject
import javax.inject.Singleton
import kotlinx.serialization.json.Json

// 신체 정보. 실패하면 ApiException 을 던진다
interface BodyProfileRepository {
    // 온보딩 기본 정보(키 · 몸무게 · 팔 길이) 저장. 저장한 뒤 온보딩이 끝났는지 돌려준다
    suspend fun saveBasic(profile: BasicBodyProfile): Boolean
}

@Singleton
class BodyProfileRepositoryImpl @Inject constructor(
    private val bodyProfileApi: BodyProfileApi,
    private val json: Json
) : BodyProfileRepository {

    // 처음 등록이라 선택 항목(악력 · 나이 · 성별)은 비워서 보낸다
    // 정밀 분석(BDY-004)에서 수정할 때는 기존 값을 채워 보내야 한다 (PUT 은 통째로 교체)
    override suspend fun saveBasic(profile: BasicBodyProfile): Boolean = apiCall(json) {
        bodyProfileApi.saveBodyProfile(
            BodyProfileRequest(
                heightCm = profile.heightCm,
                weightKg = profile.weightKg,
                armSpanCm = profile.armSpanCm
            )
        )
    }.requireData().onboardingCompleted
}
