package com.doljabi.app.feature.lgn

import androidx.annotation.RawRes
import androidx.annotation.StringRes
import com.doljabi.app.R

// 약관 · 동의 항목 (LGN-001-(002)). 본문은 res/raw/terms_*.txt (초안, 법률 검토 전)
enum class TermsType(
    @param:StringRes val titleRes: Int,
    @param:RawRes val bodyRes: Int,
    val required: Boolean
) {
    TermsOfService(R.string.lgn_terms_service, R.raw.terms_service, required = true),
    Privacy(R.string.lgn_terms_privacy, R.raw.terms_privacy, required = true),
    VideoStorage(R.string.lgn_terms_video_storage, R.raw.terms_video_storage, required = true),
    Location(R.string.lgn_terms_location, R.raw.terms_location, required = false)
}
