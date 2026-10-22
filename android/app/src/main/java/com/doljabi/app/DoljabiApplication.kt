package com.doljabi.app

import android.app.Application
import dagger.hilt.android.HiltAndroidApp

// Hilt 가 앱 전체에서 쓸 객체(서버 연결 등)를 여기서부터 만들어 나눠 준다
@HiltAndroidApp
class DoljabiApplication : Application()
