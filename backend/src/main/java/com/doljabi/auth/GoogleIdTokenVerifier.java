package com.doljabi.auth;

import com.doljabi.common.ApiException;
import com.doljabi.common.ErrorCode;
import com.doljabi.config.DoljabiProperties;
import com.nimbusds.jose.KeySourceException;
import org.springframework.http.client.SimpleClientHttpRequestFactory;
import org.springframework.security.oauth2.core.OAuth2Error;
import org.springframework.security.oauth2.core.OAuth2TokenValidator;
import org.springframework.security.oauth2.core.OAuth2TokenValidatorResult;
import org.springframework.security.oauth2.core.DelegatingOAuth2TokenValidator;
import org.springframework.security.oauth2.jwt.Jwt;
import org.springframework.security.oauth2.jwt.JwtDecoder;
import org.springframework.security.oauth2.jwt.JwtException;
import org.springframework.security.oauth2.jwt.JwtTimestampValidator;
import org.springframework.security.oauth2.jwt.NimbusJwtDecoder;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestTemplate;

import java.io.IOException;
import java.util.List;
import java.util.Set;

/**
 * Google ID 토큰 검증. Google 공개키(JWK)는 nimbus 가 가져와 캐시한다.
 * 서명·만료·iss·aud(우리 Web 클라이언트 ID)를 검사한다.
 */
@Component
public class GoogleIdTokenVerifier {

	private static final String JWKS_URI = "https://www.googleapis.com/oauth2/v3/certs";
	private static final Set<String> ISSUERS = Set.of("https://accounts.google.com", "accounts.google.com");

	private final JwtDecoder decoder;

	public GoogleIdTokenVerifier(DoljabiProperties props) {
		SimpleClientHttpRequestFactory factory = new SimpleClientHttpRequestFactory();
		factory.setConnectTimeout(3000);
		factory.setReadTimeout(3000);
		NimbusJwtDecoder nimbus = NimbusJwtDecoder.withJwkSetUri(JWKS_URI)
				.restOperations(new RestTemplate(factory))
				.build();
		nimbus.setJwtValidator(new DelegatingOAuth2TokenValidator<>(
				new JwtTimestampValidator(), issuerAndAudience(props.google().clientId())));
		this.decoder = nimbus;
	}

	public record GoogleUser(String sub, String email) {
	}

	public GoogleUser verify(String idToken) {
		try {
			Jwt jwt = decoder.decode(idToken);
			return new GoogleUser(jwt.getSubject(), jwt.getClaimAsString("email"));
		}
		catch (JwtException e) {
			throw new ApiException(isKeyFetchFailure(e) ? ErrorCode.GOOGLE_UNAVAILABLE : ErrorCode.INVALID_GOOGLE_TOKEN);
		}
	}

	private static OAuth2TokenValidator<Jwt> issuerAndAudience(String clientId) {
		return jwt -> {
			String issuer = jwt.getIssuer() == null ? null : jwt.getIssuer().toString();
			List<String> audience = jwt.getAudience();
			boolean ok = issuer != null && ISSUERS.contains(issuer)
					&& clientId != null && !clientId.isBlank()
					&& audience != null && audience.contains(clientId);
			return ok ? OAuth2TokenValidatorResult.success()
					: OAuth2TokenValidatorResult.failure(new OAuth2Error("invalid_token", "iss 또는 aud 불일치", null));
		};
	}

	/** 공개키 조회(네트워크) 실패인지, 토큰 자체가 잘못된 것인지 구분한다. */
	private static boolean isKeyFetchFailure(Throwable e) {
		for (Throwable t = e; t != null; t = t.getCause()) {
			if (t instanceof KeySourceException || t instanceof IOException) {
				return true;
			}
		}
		return false;
	}
}
