package com.doljabi.app.feature.lgn

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.em
import androidx.compose.ui.unit.sp
import androidx.hilt.navigation.compose.hiltViewModel
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.doljabi.app.R
import com.doljabi.app.core.designsystem.component.DoljabiBottomSheet
import com.doljabi.app.core.designsystem.component.rememberDoljabiSheetState
import com.doljabi.app.core.designsystem.theme.DoljabiColor
import com.doljabi.app.core.designsystem.theme.DoljabiSpacing
import com.doljabi.app.core.designsystem.theme.DoljabiTheme

// LGN-001 구글 로그인 (S15P31A203-116)
// LGN-001-(002) 약관 · 동의 시트 (S15P31A203-120). 계정 복구 시트 LGN-001-(001) 은 2차
// 권한 거부 시트 LGN-001-(003) 은 S15P31A203-121 에서 붙인다
@Composable
fun LoginRoute(
    onLoginToHome: () -> Unit,
    onLoginToOnboarding: () -> Unit,
    onTermsClick: (TermsType) -> Unit,
    modifier: Modifier = Modifier,
    viewModel: LoginViewModel = hiltViewModel()
) {
    val uiState by viewModel.uiState.collectAsStateWithLifecycle()
    val currentOnLoginToHome by rememberUpdatedState(onLoginToHome)
    val currentOnLoginToOnboarding by rememberUpdatedState(onLoginToOnboarding)
    val sheetState = rememberDoljabiSheetState()

    LaunchedEffect(uiState.afterLogin) {
        val next = uiState.afterLogin ?: return@LaunchedEffect
        // 동의 시트가 떠 있으면 끝까지 내린 뒤에 이동한다
        sheetState.hide()
        when (next) {
            AfterLogin.Home -> currentOnLoginToHome()
            AfterLogin.Onboarding -> currentOnLoginToOnboarding()
        }
        viewModel.onNavigated()
    }

    Box(modifier = modifier) {
        LoginScreen(
            uiState = uiState,
            onGoogleLoginClick = viewModel::onGoogleLoginClick
        )
        val consentSheet = uiState.consentSheet
        if (consentSheet != null) {
            DoljabiBottomSheet(
                onDismissRequest = viewModel::onConsentDismiss,
                sheetState = sheetState
            ) {
                ConsentSheetContent(
                    state = consentSheet,
                    onToggle = viewModel::onConsentToggle,
                    onToggleAll = viewModel::onConsentToggleAll,
                    onTermsClick = { type -> hideThen { onTermsClick(type) } },
                    onAgreeClick = viewModel::onConsentAgreeClick
                )
            }
        }
    }
}

@Composable
fun LoginScreen(
    uiState: LoginUiState,
    onGoogleLoginClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier
            .fillMaxSize()
            .background(DoljabiColor.Background)
            .systemBarsPadding()
            .padding(horizontal = DoljabiSpacing.Xxl),
        verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Text(
            text = stringResource(R.string.common_wordmark),
            style = MaterialTheme.typography.displayLarge,
            fontSize = WordmarkFontSize,
            fontWeight = FontWeight.Black,
            letterSpacing = WordmarkLetterSpacing
        )
        Spacer(modifier = Modifier.height(WordmarkToButtonSpace))
        GoogleSignInButton(
            onClick = onGoogleLoginClick,
            modifier = Modifier.fillMaxWidth(),
            isLoading = uiState.isLoading
        )
        // 오류 문구 자리를 늘 잡아 둬서 문구가 나타날 때 버튼이 움직이지 않게 한다
        Text(
            text = if (uiState.hasError) stringResource(R.string.lgn_error) else "",
            modifier = Modifier.padding(top = DoljabiSpacing.Md),
            style = MaterialTheme.typography.bodyMedium,
            color = DoljabiColor.Error
        )
    }
}

// 워드마크는 로고라 글자 토큰(최대 32)보다 크게 쓴다. 로고 이미지가 나오면 이미지로 바꾼다
private val WordmarkFontSize = 54.sp
private val WordmarkLetterSpacing = (-0.04).em
private val WordmarkToButtonSpace = DoljabiSpacing.Xxxl * 4

@Preview(showBackground = true)
@Composable
private fun LoginScreenPreview() {
    DoljabiTheme {
        LoginScreen(uiState = LoginUiState(), onGoogleLoginClick = {})
    }
}

@Preview(showBackground = true)
@Composable
private fun LoginScreenLoadingPreview() {
    DoljabiTheme {
        LoginScreen(uiState = LoginUiState(isLoading = true), onGoogleLoginClick = {})
    }
}

@Preview(showBackground = true)
@Composable
private fun LoginScreenErrorPreview() {
    DoljabiTheme {
        LoginScreen(uiState = LoginUiState(hasError = true), onGoogleLoginClick = {})
    }
}
