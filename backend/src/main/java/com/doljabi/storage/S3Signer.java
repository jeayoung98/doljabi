package com.doljabi.storage;

import com.doljabi.config.DoljabiProperties;

import javax.crypto.Mac;
import javax.crypto.spec.SecretKeySpec;
import java.net.URI;
import java.net.URLEncoder;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.time.Clock;
import java.time.Duration;
import java.time.Instant;
import java.time.ZoneOffset;
import java.time.format.DateTimeFormatter;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.TreeMap;

/**
 * S3 요청 서명(AWS Signature V4). SDK 없이 JDK 의 HMAC-SHA256 만 쓴다 (팀 스택에 AWS SDK 가 없어서).
 * - presign: 앱이 S3 에 직접 PUT/GET 할 URL (쿼리 서명)
 * - signedHeaders: 서버가 직접 보내는 HEAD/DELETE 의 헤더 서명
 * 규격: https://docs.aws.amazon.com/AmazonS3/latest/API/sig-v4-authenticating-requests.html
 * MinIO 처럼 S3 호환 저장소도 endpoint(path-style) 로 그대로 쓴다.
 */
public final class S3Signer {

	static final String ALGORITHM = "AWS4-HMAC-SHA256";
	static final String UNSIGNED_PAYLOAD = "UNSIGNED-PAYLOAD";
	private static final DateTimeFormatter AMZ_DATE = DateTimeFormatter.ofPattern("yyyyMMdd'T'HHmmss'Z'").withZone(ZoneOffset.UTC);
	private static final DateTimeFormatter DATE_STAMP = DateTimeFormatter.ofPattern("yyyyMMdd").withZone(ZoneOffset.UTC);

	private final String base;        // 객체 키 앞에 붙는 주소 (끝에 / 없음)
	private final String region;
	private final String accessKey;
	private final String secretKey;
	private final Clock clock;

	S3Signer(String base, String region, String accessKey, String secretKey, Clock clock) {
		this.base = base.replaceAll("/+$", "");
		this.region = region;
		this.accessKey = accessKey;
		this.secretKey = secretKey;
		this.clock = clock;
	}

	/** endpoint 가 비면 AWS 가상 호스트 주소, 있으면 {endpoint}/{bucket} (MinIO 등 path-style) */
	public static S3Signer of(DoljabiProperties.Storage s) {
		String base = s.endpoint() == null || s.endpoint().isBlank()
				? "https://" + s.bucket() + ".s3." + s.region() + ".amazonaws.com"
				: s.endpoint().replaceAll("/+$", "") + "/" + s.bucket();
		return new S3Signer(base, s.region(), s.accessKey(), s.secretKey(), Clock.systemUTC());
	}

	public URI objectUri(String key) {
		return URI.create(base + "/" + encodePath(key));
	}

	/**
	 * Presigned URL. contentType 을 주면 서명에 포함되어 클라이언트가 같은 Content-Type 헤더를 보내야만 통과한다.
	 */
	public String presign(String method, String key, Duration ttl, String contentType) {
		Instant now = clock.instant();
		String amzDate = AMZ_DATE.format(now);
		String scope = DATE_STAMP.format(now) + "/" + region + "/s3/aws4_request";
		URI uri = objectUri(key);

		TreeMap<String, String> headers = new TreeMap<>();
		headers.put("host", hostHeader(uri));
		if (contentType != null) {
			headers.put("content-type", contentType);
		}
		String signedHeaders = String.join(";", headers.keySet());

		TreeMap<String, String> query = new TreeMap<>();
		query.put("X-Amz-Algorithm", ALGORITHM);
		query.put("X-Amz-Credential", accessKey + "/" + scope);
		query.put("X-Amz-Date", amzDate);
		query.put("X-Amz-Expires", String.valueOf(ttl.toSeconds()));
		query.put("X-Amz-SignedHeaders", signedHeaders);
		String canonicalQuery = canonicalQuery(query);

		String canonical = canonicalRequest(method, uri.getRawPath(), canonicalQuery, headers, signedHeaders, UNSIGNED_PAYLOAD);
		String signature = sign(canonical, amzDate, scope);
		return uri + "?" + canonicalQuery + "&X-Amz-Signature=" + signature;
	}

	/** 서버가 직접 보내는 요청(HEAD·DELETE)에 붙일 헤더. 본문은 없다고 본다. */
	public Map<String, String> signedHeaders(String method, String key) {
		return signedHeaders(method, key, Map.of(), UNSIGNED_PAYLOAD);
	}

	Map<String, String> signedHeaders(String method, String key, Map<String, String> extraHeaders, String payloadHash) {
		Instant now = clock.instant();
		String amzDate = AMZ_DATE.format(now);
		String scope = DATE_STAMP.format(now) + "/" + region + "/s3/aws4_request";
		URI uri = objectUri(key);

		TreeMap<String, String> headers = new TreeMap<>();
		headers.put("host", hostHeader(uri));
		headers.put("x-amz-content-sha256", payloadHash);
		headers.put("x-amz-date", amzDate);
		extraHeaders.forEach((k, v) -> headers.put(k.toLowerCase(), v));
		String signedHeaders = String.join(";", headers.keySet());

		String canonical = canonicalRequest(method, uri.getRawPath(), "", headers, signedHeaders, payloadHash);
		String signature = sign(canonical, amzDate, scope);

		Map<String, String> out = new LinkedHashMap<>(headers);
		out.remove("host");   // HTTP 클라이언트가 붙인다
		out.put("Authorization", ALGORITHM + " Credential=" + accessKey + "/" + scope
				+ ", SignedHeaders=" + signedHeaders + ", Signature=" + signature);
		return out;
	}

	// ---- 규격 조각들 ----

	private static String canonicalRequest(String method, String path, String query, TreeMap<String, String> headers,
			String signedHeaders, String payloadHash) {
		StringBuilder sb = new StringBuilder(method).append('\n').append(path).append('\n').append(query).append('\n');
		headers.forEach((k, v) -> sb.append(k).append(':').append(v.trim()).append('\n'));
		return sb.append('\n').append(signedHeaders).append('\n').append(payloadHash).toString();
	}

	private String sign(String canonicalRequest, String amzDate, String scope) {
		String stringToSign = ALGORITHM + "\n" + amzDate + "\n" + scope + "\n" + hex(sha256(canonicalRequest));
		byte[] key = ("AWS4" + secretKey).getBytes(StandardCharsets.UTF_8);
		for (String part : scope.split("/")) {   // date → region → s3 → aws4_request
			key = hmac(key, part);
		}
		return hex(hmac(key, stringToSign));
	}

	private static String canonicalQuery(TreeMap<String, String> query) {
		StringBuilder sb = new StringBuilder();
		query.forEach((k, v) -> sb.append(sb.isEmpty() ? "" : "&").append(encode(k)).append('=').append(encode(v)));
		return sb.toString();
	}

	static String hostHeader(URI uri) {
		return uri.getPort() == -1 ? uri.getHost() : uri.getHost() + ":" + uri.getPort();
	}

	/** 키의 각 조각을 RFC 3986 으로 인코딩. '/' 는 유지 */
	static String encodePath(String key) {
		return java.util.Arrays.stream(key.split("/", -1)).map(S3Signer::encode)
				.collect(java.util.stream.Collectors.joining("/"));
	}

	static String encode(String s) {
		return URLEncoder.encode(s, StandardCharsets.UTF_8)
				.replace("+", "%20").replace("*", "%2A").replace("%7E", "~");
	}

	private static byte[] sha256(String s) {
		try {
			return MessageDigest.getInstance("SHA-256").digest(s.getBytes(StandardCharsets.UTF_8));
		}
		catch (Exception e) {
			throw new IllegalStateException(e);
		}
	}

	private static byte[] hmac(byte[] key, String data) {
		try {
			Mac mac = Mac.getInstance("HmacSHA256");
			mac.init(new SecretKeySpec(key, "HmacSHA256"));
			return mac.doFinal(data.getBytes(StandardCharsets.UTF_8));
		}
		catch (Exception e) {
			throw new IllegalStateException(e);
		}
	}

	private static String hex(byte[] bytes) {
		return HexFormat.of().formatHex(bytes);
	}
}
