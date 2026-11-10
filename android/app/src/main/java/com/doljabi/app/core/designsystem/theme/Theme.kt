package com.doljabi.app.core.designsystem.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable

// 라이트 한 가지만 쓴다. 다크 모드와 기기 색 자동 적용(dynamic color)은 쓰지 않는다
// Material3 기본값(보라 계열)이 섞여 나오지 않도록 쓰는 역할을 모두 DoljabiColor 로 채운다
private val DoljabiColorScheme = lightColorScheme(
    primary = DoljabiColor.Primary,
    onPrimary = DoljabiColor.OnPrimary,
    primaryContainer = DoljabiColor.Primary,
    onPrimaryContainer = DoljabiColor.OnPrimary,
    secondary = DoljabiColor.Primary,
    onSecondary = DoljabiColor.OnPrimary,
    secondaryContainer = DoljabiColor.Border,
    onSecondaryContainer = DoljabiColor.TextPrimary,
    tertiary = DoljabiColor.Primary,
    onTertiary = DoljabiColor.OnPrimary,
    background = DoljabiColor.Background,
    onBackground = DoljabiColor.TextPrimary,
    surface = DoljabiColor.Background,
    onSurface = DoljabiColor.TextPrimary,
    surfaceVariant = DoljabiColor.Background,
    onSurfaceVariant = DoljabiColor.TextSecondary,
    surfaceTint = DoljabiColor.Background,
    surfaceContainerLowest = DoljabiColor.Background,
    surfaceContainerLow = DoljabiColor.Background,
    surfaceContainer = DoljabiColor.Background,
    surfaceContainerHigh = DoljabiColor.Background,
    surfaceContainerHighest = DoljabiColor.Background,
    inverseSurface = DoljabiColor.Primary,
    inverseOnSurface = DoljabiColor.OnPrimary,
    outline = DoljabiColor.Border,
    outlineVariant = DoljabiColor.Border,
    error = DoljabiColor.Error,
    onError = DoljabiColor.OnPrimary
)

@Composable
fun DoljabiTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = DoljabiColorScheme,
        typography = DoljabiTypography,
        content = content
    )
}
