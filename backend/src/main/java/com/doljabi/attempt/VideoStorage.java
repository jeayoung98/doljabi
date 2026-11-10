package com.doljabi.attempt;

import com.doljabi.common.ApiException;
import com.doljabi.common.ErrorCode;
import com.doljabi.config.DoljabiProperties;
import com.doljabi.storage.S3Signer;
import lombok.extern.slf4j.Slf4j;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.http.client.SimpleClientHttpRequestFactory;
import org.springframework.stereotype.Component;
import org.springframework.web.client.HttpClientErrorException;
import org.springframework.web.client.RestClient;
import org.springframework.web.client.RestClientException;

import java.time.Duration;
import java.util.List;
import java.util.Optional;

/**
 * 영상·T자 사진 저장소(S3). 서버는 파일을 받지 않고 Presigned URL 만 발급하며, 존재 확인(HEAD)·삭제(DELETE)만 직접 호출한다.
 * 서명은 S3Signer(SigV4, SDK 없음). 설정은 application.yml 의 doljabi.storage.*
 *
 * 모드
 * - stub (doljabi.storage.stub=true, local 프로필): S3 없이 앱 흐름을 끝까지 테스트. URL 은 가짜, 객체는 항상 "있다"(크기 모름).
 * - 미설정 (bucket·키 비어 있음): isAvailable=false → STORAGE_UNAVAILABLE.
 * - 설정됨: 진짜 S3 (또는 S3_ENDPOINT 의 MinIO).
 */
@Slf4j
@Component
public class VideoStorage {

	public static final Duration UPLOAD_URL_TTL = Duration.ofMinutes(30);
	/** stub 모드에서 크기를 모를 때 */
	public static final long SIZE_UNKNOWN = -1L;

	public record ObjectMeta(long sizeBytes, String contentType) {
	}

	private final boolean stub;
	private final S3Signer signer;   // null 이면 미설정
	private final RestClient http;

	public VideoStorage(DoljabiProperties props) {
		DoljabiProperties.Storage s = props.storage();
		this.stub = s != null && s.stub();
		this.signer = !stub && s != null && notBlank(s.bucket()) && notBlank(s.accessKey()) && notBlank(s.secretKey())
				? S3Signer.of(s) : null;
		SimpleClientHttpRequestFactory factory = new SimpleClientHttpRequestFactory();
		factory.setConnectTimeout(3000);
		factory.setReadTimeout(5000);
		this.http = RestClient.builder().requestFactory(factory).build();
		log.info("저장소 모드: {}", stub ? "stub" : signer == null ? "미설정" : "S3");
	}

	/** 저장소에 접근 가능한지. false 면 STORAGE_UNAVAILABLE 로 응답한다. */
	public boolean isAvailable() {
		return stub || signer != null;
	}

	/** Presigned PUT URL (Content-Type 고정). 발급할 수 없으면 empty (시도 저장 API 는 그래도 201, uploadUrl = null). */
	public Optional<String> presignPut(String s3Key, String contentType) {
		return presignPut(s3Key, contentType, UPLOAD_URL_TTL);
	}

	public Optional<String> presignPut(String s3Key, String contentType, Duration ttl) {
		if (stub) {
			return Optional.of("https://stub.invalid/" + s3Key);
		}
		return signer == null ? Optional.empty() : Optional.of(signer.presign("PUT", s3Key, ttl, contentType));
	}

	/** Presigned GET URL (T자 사진 조회 등). */
	public Optional<String> presignGet(String s3Key, Duration ttl) {
		if (stub) {
			return Optional.of("https://stub.invalid/" + s3Key);
		}
		return signer == null ? Optional.empty() : Optional.of(signer.presign("GET", s3Key, ttl, null));
	}

	/** 객체 메타(HEAD). 객체가 없으면 empty, 저장소 장애면 STORAGE_UNAVAILABLE. stub 모드는 크기 모름·형식 null. */
	public Optional<ObjectMeta> head(String s3Key) {
		if (stub) {
			return Optional.of(new ObjectMeta(SIZE_UNKNOWN, null));
		}
		if (signer == null) {
			throw new ApiException(ErrorCode.STORAGE_UNAVAILABLE);
		}
		try {
			ResponseEntity<Void> res = http.head().uri(signer.objectUri(s3Key))
					.headers(h -> signer.signedHeaders("HEAD", s3Key).forEach(h::set))
					.retrieve().toBodilessEntity();
			MediaType type = res.getHeaders().getContentType();
			return Optional.of(new ObjectMeta(res.getHeaders().getContentLength(), type == null ? null : type.toString()));
		}
		catch (HttpClientErrorException.NotFound e) {
			// ponytail: AWS 는 ListBucket 권한이 없으면 없는 객체에 403 을 준다. 그 경우는 버킷 정책에서 s3:ListBucket 을 열어 준다.
			return Optional.empty();
		}
		catch (RestClientException e) {
			log.warn("S3 HEAD 실패 key={}", s3Key, e);
			throw new ApiException(ErrorCode.STORAGE_UNAVAILABLE);
		}
	}

	/** 객체 크기(byte). 객체가 없으면 empty. stub 모드는 SIZE_UNKNOWN. */
	public Optional<Long> objectSize(String s3Key) {
		return head(s3Key).map(ObjectMeta::sizeBytes);
	}

	/**
	 * 객체 삭제 (탈퇴 30일 경과, T자 사진 교체). 이미 없는 객체는 성공으로 본다.
	 * 그 밖의 실패는 예외를 그대로 던져 호출자가 롤백·재시도를 정한다.
	 */
	public void deleteObjects(List<String> s3Keys) {
		if (stub || s3Keys.isEmpty()) {
			return;
		}
		if (signer == null) {
			throw new IllegalStateException("S3 미설정: 객체를 지울 수 없다");
		}
		for (String key : s3Keys) {
			try {
				http.delete().uri(signer.objectUri(key))
						.headers(h -> signer.signedHeaders("DELETE", key).forEach(h::set))
						.retrieve().toBodilessEntity();
			}
			catch (HttpClientErrorException.NotFound e) {
				// 이미 없음
			}
		}
	}

	private static boolean notBlank(String s) {
		return s != null && !s.isBlank();
	}
}
