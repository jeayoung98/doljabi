package com.doljabi.app.core.designsystem.theme

import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

// 돌잡이 디자인 토큰. 화면에서는 숫자 대신 이 값만 쓴다.
// 사용 예: Modifier.padding(DoljabiPadding.Screen).clip(RoundedCornerShape(DoljabiRadius.Md))

object DoljabiColor {
    val Primary = Color(0xFF1D1D1D)
    val OnPrimary = Color(0xFFFFFFFF)

    // 제안값: 아직 디자인에서 정해지지 않음
    val Background = Color(0xFFFFFFFF)
    val TextPrimary = Color(0xFF1D1D1D)
    val TextSecondary = Color(0xFF767676)
    val Border = Color(0xFFD0D0D0)
    val Error = Color(0xFFE1422F)
}

// 홀드(돌) 색. 돌 색을 포인트 컬러로 쓸 때 이 값을 그대로 쓴다.
object StoneColor {
    val White = Color(0xFFFDF3E6)
    val Yellow = Color(0xFFFFDA45)
    val Orange = Color(0xFFFF9E0C)
    val Green = Color(0xFF70B139)
    val Blue = Color(0xFF4767D6)
    val Red = Color(0xFFE1422F)
    val Pink = Color(0xFFF28EA0)
    val Purple = Color(0xFF8B5CD6) // 추가: 파랑(4767D6)과 같은 밝기로 맞춘 값
    val Brown = Color(0xFF886443)
    val Black = Color(0xFF1D1D1D)
    val Gray = Color(0xFFD0D0D0)
}

// 암장별 난이도 색. 이름은 암장명_레벨_색상, 레벨은 쉬운 순서 1부터.
@Suppress("ObjectPropertyName", "ktlint:standard:property-naming")
object GymLevelColor {
    // 클라이밍파크: 음료 이름 난이도
    val park_1_yellow = StoneColor.Yellow // 바나나우유 VB
    val park_2_pink = StoneColor.Pink // 딸기우유 V0
    val park_3_blue = StoneColor.Blue // 포카리스웨트 V0
    val park_4_red = StoneColor.Red // 파워에이드 V0~V1
    val park_5_purple = StoneColor.Purple // 아메리카노 V1~V3
    val park_6_brown = StoneColor.Brown // 에스프레소 V3~V5
    val park_7_gray = StoneColor.Gray // 핫식스 V5~V6
    val park_8_black = StoneColor.Black // 몬스터 V6~V8
    val park_9_white = StoneColor.White // 물 V8~

    // 더클라임: 스티커 색 난이도 (홀드 색이 아니라 스티커 색)
    val theclimb_1_white = StoneColor.White
    val theclimb_2_yellow = StoneColor.Yellow
    val theclimb_3_orange = StoneColor.Orange
    val theclimb_4_green = StoneColor.Green
    val theclimb_5_blue = StoneColor.Blue
    val theclimb_6_red = StoneColor.Red
    val theclimb_7_pink = StoneColor.Pink
    val theclimb_8_purple = StoneColor.Purple
    val theclimb_9_gray = StoneColor.Gray
    val theclimb_10_brown = StoneColor.Brown
}

// 4dp 단위 간격. 요소 사이 간격(Arrangement.spacedBy, Spacer)에 쓴다.
object DoljabiSpacing {
    val Xxs = 2.dp
    val Xs = 4.dp
    val Sm = 8.dp
    val Md = 12.dp
    val Lg = 16.dp
    val Xl = 20.dp
    val Xxl = 24.dp
    val Xxxl = 32.dp
}

// 컴포넌트 안쪽 여백
object DoljabiPadding {
    val Screen = 20.dp // 화면 좌우
    val Card = 16.dp
    val ButtonHorizontal = 16.dp
    val ButtonVertical = 12.dp
    val Chip = 8.dp
}

// 모서리 둥글기. RoundedCornerShape(DoljabiRadius.Md) 처럼 쓴다.
object DoljabiRadius {
    val Xs = 4.dp
    val Sm = 8.dp
    val Md = 12.dp
    val Lg = 16.dp
    val Xl = 24.dp
    val Full = 999.dp // 알약·원형
}

object DoljabiFontSize {
    val Caption = 12.sp
    val Body2 = 14.sp
    val Body1 = 16.sp
    val Subtitle = 18.sp
    val Title = 20.sp
    val Headline = 24.sp
    val Display = 32.sp
}

// 그림자 깊이. Modifier.shadow(DoljabiElevation.Md, shape) 처럼 쓴다.
object DoljabiElevation {
    val None = 0.dp
    val Sm = 2.dp
    val Md = 4.dp
    val Lg = 8.dp
    val Xl = 16.dp
}

// 선 두께
object DoljabiBorder {
    val Thin = 1.dp
    val Thick = 2.dp
}

// 컴포넌트 크기 (S15P31A203-86 에서 추가). v7 값을 4dp 단위에 가깝게 맞췄다
object DoljabiSize {
    val Button = 56.dp // 주 · 보조 · 카메라 버튼 높이
    val ButtonIcon = 20.dp // 버튼 안 아이콘
    val TopBar = 60.dp
    val IconButton = 40.dp // 뒤로, MY
    val Icon = 24.dp
    val Chip = 32.dp // v7 30
    val ChipDot = 8.dp // v7 7
    val TabBar = 56.dp // v7 58
    val TabBarItem = 48.dp
    val SheetHandleWidth = 40.dp
    val SheetHandleHeight = 4.dp
    val CheckCircle = 24.dp // 약관 · 선택 체크 원 (v7 22)
    val CheckIcon = 16.dp
    val ConsentRow = 48.dp // 약관 시트 한 줄 (v7 46)
    val PermissionName = 48.dp // 약관 시트 권한 이름 칸
    val ListRow = 64.dp // 목록 · 아코디언 한 줄 (ONB-001, BDY-001)
}
