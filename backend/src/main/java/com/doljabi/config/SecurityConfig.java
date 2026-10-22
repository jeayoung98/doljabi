package com.doljabi.config;

import com.doljabi.auth.TokenAuthFilter;
import com.doljabi.auth.TokenService;
import com.doljabi.common.ErrorCode;
import com.doljabi.common.ErrorResponseWriter;
import com.doljabi.user.UserRepository;
import lombok.RequiredArgsConstructor;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.security.config.annotation.web.builders.HttpSecurity;
import org.springframework.security.config.annotation.web.configuration.EnableWebSecurity;
import org.springframework.security.config.annotation.web.configurers.AbstractHttpConfigurer;
import org.springframework.security.config.http.SessionCreationPolicy;
import org.springframework.security.web.SecurityFilterChain;
import org.springframework.security.web.authentication.UsernamePasswordAuthenticationFilter;

/** 세션 없는 토큰 인증. 로그인·재발급·헬스체크·Swagger 만 열어 두고 나머지는 토큰 필수. */
@Configuration
@EnableWebSecurity
@RequiredArgsConstructor
public class SecurityConfig {

	private final TokenService tokenService;
	private final UserRepository userRepository;
	private final ErrorResponseWriter errorWriter;

	@Bean
	public SecurityFilterChain securityFilterChain(HttpSecurity http) throws Exception {
		http
				.csrf(AbstractHttpConfigurer::disable)
				.formLogin(AbstractHttpConfigurer::disable)
				.httpBasic(AbstractHttpConfigurer::disable)
				.logout(AbstractHttpConfigurer::disable)
				.sessionManagement(s -> s.sessionCreationPolicy(SessionCreationPolicy.STATELESS))
				.authorizeHttpRequests(a -> a
						.requestMatchers(
								"/api/v1/auth/google", "/api/v1/auth/refresh", "/api/v1/auth/dev-login",
								"/api/v1/auth/dev-withdraw-cleanup",
								"/api/actuator/health",
								"/api/docs", "/api/swagger-ui/**", "/api/v3/api-docs/**")   // springdoc 경로 (application.yml)
						.permitAll()
						.anyRequest().authenticated())
				.exceptionHandling(e -> e
						.authenticationEntryPoint((req, res, ex) -> errorWriter.write(res, ErrorCode.UNAUTHORIZED))
						.accessDeniedHandler((req, res, ex) -> errorWriter.write(res, ErrorCode.FORBIDDEN)))
				.addFilterBefore(new TokenAuthFilter(tokenService, userRepository, errorWriter),
						UsernamePasswordAuthenticationFilter.class);
		return http.build();
	}
}
