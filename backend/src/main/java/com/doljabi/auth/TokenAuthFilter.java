package com.doljabi.auth;

import com.doljabi.common.ApiException;
import com.doljabi.common.ErrorCode;
import com.doljabi.common.ErrorResponseWriter;
import com.doljabi.user.User;
import com.doljabi.user.UserRepository;
import com.doljabi.user.UserStatus;
import jakarta.servlet.FilterChain;
import jakarta.servlet.ServletException;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;
import lombok.RequiredArgsConstructor;
import org.springframework.http.HttpHeaders;
import org.springframework.security.authentication.UsernamePasswordAuthenticationToken;
import org.springframework.security.core.authority.SimpleGrantedAuthority;
import org.springframework.security.core.context.SecurityContextHolder;
import org.springframework.web.filter.OncePerRequestFilter;

import java.io.IOException;
import java.util.List;

/**
 * 요청마다 한 번 실행된다. Authorization: Bearer {accessToken} 이 있으면 Redis 에서 찾아 AuthUser 를 SecurityContext 에 넣는다.
 * 헤더가 없으면 그냥 통과시키고, 보호된 경로라면 뒤의 Security 가 401 을 낸다.
 */
@RequiredArgsConstructor
public class TokenAuthFilter extends OncePerRequestFilter {

	private final TokenService tokenService;
	private final UserRepository userRepository;
	private final ErrorResponseWriter errorWriter;

	@Override
	protected void doFilterInternal(HttpServletRequest request, HttpServletResponse response, FilterChain chain)
			throws ServletException, IOException {
		String header = request.getHeader(HttpHeaders.AUTHORIZATION);
		if (header == null || !header.startsWith("Bearer ")) {
			chain.doFilter(request, response);
			return;
		}
		try {
			Long userId = tokenService.parseAccess(header.substring("Bearer ".length()));
			User user = userRepository.findById(userId)
					.filter(u -> u.getStatus() == UserStatus.ACTIVE)   // 탈퇴 유예(WITHDRAW_PENDING)·DELETED 는 전부 401 (명세 205)
					.orElseThrow(() -> new ApiException(ErrorCode.UNAUTHORIZED));
			AuthUser principal = new AuthUser(user.getId(), user.isOnboardingCompleted());
			var authentication = new UsernamePasswordAuthenticationToken(
					principal, null, List.of(new SimpleGrantedAuthority("ROLE_USER")));
			SecurityContextHolder.getContext().setAuthentication(authentication);
		}
		catch (ApiException e) {
			errorWriter.write(response, e.getCode());
			return;
		}
		chain.doFilter(request, response);
	}
}
