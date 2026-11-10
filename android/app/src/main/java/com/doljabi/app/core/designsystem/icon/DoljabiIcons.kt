package com.doljabi.app.core.designsystem.icon

import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.graphics.vector.addPathNodes
import androidx.compose.ui.unit.dp

// 와이어프레임 v7 의 SVG 아이콘을 옮긴 것. 24 x 24 기준이고 색은 Icon(tint) 로 바꾼다
object DoljabiIcons {
    val Back: ImageVector = strokeIcon("Back", 2f, "M15 5l-7 7 7 7")
    val Check: ImageVector = strokeIcon("Check", 1.9f, "M5 12.5l4.5 4.5L19 7.5")
    val Retry: ImageVector = strokeIcon("Retry", 1.9f, "M4 12a8 8 0 1 1 2.3 5.6M4 18v-4h4")

    // 하단 탭바
    val TabHome: ImageVector = strokeIcon(
        "TabHome",
        1.8f,
        "M7.2 6.4 13 3.6l5.6 3.2 1.6 7.4-4.4 5.6H8.6l-4.6-4.6z",
        "M7.2 6.4l2.8 5h6.4l2.2-4.6",
        "M10 11.4l-1.4 8.4M16.4 11.4l-.6 8.4"
    )
    val TabClimb: ImageVector = strokeIcon(
        "TabClimb",
        1.8f,
        "M2.8 20.2 9.2 10l3.6 5.2 2.4-3.4 6 8.4z",
        "M15.2 11.8V3.6l4.4 1.9-4.4 1.9"
    )
    val TabRanking: ImageVector = strokeIcon(
        "TabRanking",
        1.8f,
        "M8 4h8v5a4 4 0 0 1-8 0z",
        "M8 6H5.2a2.8 2.8 0 0 0 3.2 3.9M16 6h2.8a2.8 2.8 0 0 1-3.2 3.9",
        "M12 13v4M8.5 20.5h7M10 17h4v3.5h-4z"
    )
    val TabArchive: ImageVector = strokeIcon(
        "TabArchive",
        1.8f,
        "M6 6.5h9a2.5 2.5 0 0 1 2.5 2.5v9a2.5 2.5 0 0 1-2.5 2.5H6" +
            "A2.5 2.5 0 0 1 3.5 18V9A2.5 2.5 0 0 1 6 6.5z",
        "M7 3.5h10.5a3 3 0 0 1 3 3V17",
        "M3.5 17l4-4.2 3.2 3.2 2.3-2.3 4.5 4.5"
    )
    val TabBody: ImageVector = fillIcon(
        "TabBody",
        "M14.4 3.9a2.4 2.4 0 1 1-4.8 0a2.4 2.4 0 1 1 4.8 0z",
        "M8.6 7.6h6.8a1.9 1.9 0 0 1 1.9 1.9v5.6a.95.95 0 0 1-1.9 0v-4.7h-.5v10.8" +
            "a1.15 1.15 0 0 1-2.3 0v-6h-1.2v6a1.15 1.15 0 0 1-2.3 0V10.4h-.5v4.7" +
            "a.95.95 0 0 1-1.9 0V9.5a1.9 1.9 0 0 1 1.9-1.9z"
    )
}

private fun iconBuilder(name: String): ImageVector.Builder = ImageVector.Builder(
    name = name,
    defaultWidth = 24.dp,
    defaultHeight = 24.dp,
    viewportWidth = 24f,
    viewportHeight = 24f
)

private fun strokeIcon(name: String, strokeWidth: Float, vararg paths: String): ImageVector {
    val builder = iconBuilder(name)
    paths.forEach { path ->
        builder.addPath(
            pathData = addPathNodes(path),
            stroke = SolidColor(Color.Black),
            strokeLineWidth = strokeWidth,
            strokeLineCap = StrokeCap.Round,
            strokeLineJoin = StrokeJoin.Round
        )
    }
    return builder.build()
}

private fun fillIcon(name: String, vararg paths: String): ImageVector {
    val builder = iconBuilder(name)
    paths.forEach { path ->
        builder.addPath(pathData = addPathNodes(path), fill = SolidColor(Color.Black))
    }
    return builder.build()
}
