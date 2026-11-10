package com.doljabi.app.core.network

import javax.inject.Inject
import javax.inject.Singleton
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.asSharedFlow

// 로그인이 풀렸을 때(재발급 실패 · 탈퇴 회원) 앱에 알린다. 앱 틀에서 받아 로그인 화면으로 보낸다
// 화면 쪽 연결은 로그인 화면 작업(S15P31A203-116)에서 한다
@Singleton
class AuthSessionEvents @Inject constructor() {
    private val loggedOut = MutableSharedFlow<Unit>(extraBufferCapacity = 1)

    val sessionExpired: SharedFlow<Unit> = loggedOut.asSharedFlow()

    fun notifySessionExpired() {
        loggedOut.tryEmit(Unit)
    }
}
