package com.doljabi.app.core.designsystem.theme

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.tooling.preview.Preview

// 토큰을 눈으로 확인하는 미리보기. 앱 화면에는 쓰지 않는다

@Preview(showBackground = true, widthDp = 360)
@Composable
private fun TypographyPreview() {
    DoljabiTheme {
        val type = MaterialTheme.typography
        Column(
            modifier = Modifier.padding(DoljabiPadding.Screen),
            verticalArrangement = Arrangement.spacedBy(DoljabiSpacing.Sm)
        ) {
            Text("완등 32 Display", style = type.displaySmall)
            Text("화면 제목 24 Headline", style = type.headlineSmall)
            Text("섹션 제목 20 Title", style = type.titleLarge)
            Text("시트 제목 18 Subtitle", style = type.titleMedium)
            Text("본문 16 오른발을 빨강 홀드에 올려요", style = type.bodyLarge)
            Text("보조 14 오른손이 9cm 더 닿아요", style = type.bodyMedium)
            Text("캡션 12 Oct. 22", style = type.bodySmall)
            Text("버튼 16 다시 오르기", style = type.labelLarge)
            Text("칩 14 클라이밍파크", style = type.labelMedium)
        }
    }
}

@Preview(showBackground = true, widthDp = 360)
@Composable
private fun ColorPreview() {
    DoljabiTheme {
        Column(
            modifier = Modifier.padding(DoljabiPadding.Screen),
            verticalArrangement = Arrangement.spacedBy(DoljabiSpacing.Md)
        ) {
            Row(horizontalArrangement = Arrangement.spacedBy(DoljabiSpacing.Sm)) {
                ColorChip(DoljabiColor.Primary)
                ColorChip(DoljabiColor.Background)
                ColorChip(DoljabiColor.TextSecondary)
                ColorChip(DoljabiColor.Border)
                ColorChip(DoljabiColor.Error)
            }
            Row(horizontalArrangement = Arrangement.spacedBy(DoljabiSpacing.Sm)) {
                ColorChip(StoneColor.White)
                ColorChip(StoneColor.Yellow)
                ColorChip(StoneColor.Orange)
                ColorChip(StoneColor.Green)
                ColorChip(StoneColor.Blue)
                ColorChip(StoneColor.Red)
            }
            Row(horizontalArrangement = Arrangement.spacedBy(DoljabiSpacing.Sm)) {
                ColorChip(StoneColor.Pink)
                ColorChip(StoneColor.Purple)
                ColorChip(StoneColor.Brown)
                ColorChip(StoneColor.Black)
                ColorChip(StoneColor.Gray)
            }
        }
    }
}

@Composable
private fun ColorChip(color: Color, modifier: Modifier = Modifier) {
    Box(
        modifier = modifier
            .size(DoljabiSpacing.Xxxl)
            .background(color, RoundedCornerShape(DoljabiRadius.Sm))
            .border(DoljabiBorder.Thin, DoljabiColor.Border, RoundedCornerShape(DoljabiRadius.Sm))
    )
}
