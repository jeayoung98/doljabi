package com.doljabi.storage;

import org.junit.jupiter.api.Test;

import java.time.Clock;
import java.time.Duration;
import java.time.Instant;
import java.time.ZoneOffset;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * AWS 문서의 공식 예제값으로 서명을 검증한다 (키·시각·기대 서명 모두 문서 그대로).
 * https://docs.aws.amazon.com/AmazonS3/latest/API/sigv4-query-string-auth.html
 * https://docs.aws.amazon.com/AmazonS3/latest/API/sig-v4-header-based-auth.html
 */
class S3SignerTest {

	private final S3Signer signer = new S3Signer("https://examplebucket.s3.amazonaws.com", "us-east-1",
			"AKIAIOSFODNN7EXAMPLE", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
			Clock.fixed(Instant.parse("2013-05-24T00:00:00Z"), ZoneOffset.UTC));

	@Test
	void presignedGetMatchesAwsExample() {
		String url = signer.presign("GET", "test.txt", Duration.ofSeconds(86400), null);
		assertEquals("https://examplebucket.s3.amazonaws.com/test.txt"
				+ "?X-Amz-Algorithm=AWS4-HMAC-SHA256"
				+ "&X-Amz-Credential=AKIAIOSFODNN7EXAMPLE%2F20130524%2Fus-east-1%2Fs3%2Faws4_request"
				+ "&X-Amz-Date=20130524T000000Z&X-Amz-Expires=86400&X-Amz-SignedHeaders=host"
				+ "&X-Amz-Signature=aeeed9bbccd4d02ee5c0109b86d86835f995330da4c265957d157751f604d404", url);
	}

	@Test
	void headerAuthMatchesAwsExample() {
		String emptyPayloadHash = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
		Map<String, String> headers = signer.signedHeaders("GET", "test.txt", Map.of("Range", "bytes=0-9"), emptyPayloadHash);
		assertEquals("AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request,"
				+ " SignedHeaders=host;range;x-amz-content-sha256;x-amz-date,"
				+ " Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41",
				headers.get("Authorization"));
		assertEquals("20130524T000000Z", headers.get("x-amz-date"));
	}

	@Test
	void keyWithSpacesAndKoreanIsEncodedOnce() {
		assertEquals("videos/12/a%20b/%ED%95%9C.mp4", S3Signer.encodePath("videos/12/a b/한.mp4"));
		assertEquals("https://examplebucket.s3.amazonaws.com/videos/12/a%20b/%ED%95%9C.mp4",
				signer.objectUri("videos/12/a b/한.mp4").toString());
	}
}
