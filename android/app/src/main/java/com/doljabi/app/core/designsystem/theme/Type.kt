package com.doljabi.app.core.designsystem.theme

import androidx.compose.material3.Typography
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.em
import com.doljabi.app.R

// Noto Sans KR. 한글 11,172자와 영문·기호만 남겨 줄인 파일이다 (라이선스 android/licenses/NotoSansKR-OFL.txt)
// 굵기는 400·500·700·900 네 가지만 넣었다. 다른 굵기를 쓰면 가장 가까운 굵기로 그려진다
val NotoSansKr = FontFamily(
    Font(R.font.noto_sans_kr_regular, FontWeight.Normal),
    Font(R.font.noto_sans_kr_medium, FontWeight.Medium),
    Font(R.font.noto_sans_kr_bold, FontWeight.Bold),
    Font(R.font.noto_sans_kr_black, FontWeight.Black)
)

// 와이어프레임 v7 기준 자간 -0.02em
private val DoljabiLetterSpacing = (-0.02).em

private fun doljabiTextStyle(
    fontSize: TextUnit,
    fontWeight: FontWeight,
    lineHeight: TextUnit
): TextStyle = TextStyle(
    fontFamily = NotoSansKr,
    fontWeight = fontWeight,
    fontSize = fontSize,
    lineHeight = lineHeight,
    letterSpacing = DoljabiLetterSpacing
)

private val DisplayStyle = doljabiTextStyle(DoljabiFontSize.Display, FontWeight.Black, 1.25.em)
private val HeadlineStyle = doljabiTextStyle(DoljabiFontSize.Headline, FontWeight.Bold, 1.3.em)

// DoljabiFontSize 단계를 Material3 글자 역할에 연결한다. 화면에서는 MaterialTheme.typography.xxx 로 쓴다
// | 역할 | 크기 | 굵기 | 쓰임 |
// | display* | Display 32 | 900 | 큰 숫자, 완등 같은 강조 |
// | headline* | Headline 24 | 700 | 화면 제목 |
// | titleLarge | Title 20 | 700 | 섹션 제목 |
// | titleMedium | Subtitle 18 | 700 | 시트·카드 제목 |
// | titleSmall | Body1 16 | 700 | 항목 이름 |
// | bodyLarge | Body1 16 | 400 | 본문 |
// | bodyMedium | Body2 14 | 400 | 보조 설명 |
// | bodySmall | Caption 12 | 400 | 캡션 |
// | labelLarge | Body1 16 | 700 | 버튼 |
// | labelMedium | Body2 14 | 500 | 칩, 탭 |
// | labelSmall | Caption 12 | 500 | 배지, 작은 라벨 |
val DoljabiTypography = Typography(
    displayLarge = DisplayStyle,
    displayMedium = DisplayStyle,
    displaySmall = DisplayStyle,
    headlineLarge = HeadlineStyle,
    headlineMedium = HeadlineStyle,
    headlineSmall = HeadlineStyle,
    titleLarge = doljabiTextStyle(DoljabiFontSize.Title, FontWeight.Bold, 1.3.em),
    titleMedium = doljabiTextStyle(DoljabiFontSize.Subtitle, FontWeight.Bold, 1.35.em),
    titleSmall = doljabiTextStyle(DoljabiFontSize.Body1, FontWeight.Bold, 1.4.em),
    bodyLarge = doljabiTextStyle(DoljabiFontSize.Body1, FontWeight.Normal, 1.5.em),
    bodyMedium = doljabiTextStyle(DoljabiFontSize.Body2, FontWeight.Normal, 1.5.em),
    bodySmall = doljabiTextStyle(DoljabiFontSize.Caption, FontWeight.Normal, 1.4.em),
    labelLarge = doljabiTextStyle(DoljabiFontSize.Body1, FontWeight.Bold, 1.25.em),
    labelMedium = doljabiTextStyle(DoljabiFontSize.Body2, FontWeight.Medium, 1.3.em),
    labelSmall = doljabiTextStyle(DoljabiFontSize.Caption, FontWeight.Medium, 1.3.em)
)
