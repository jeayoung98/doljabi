package com.doljabi.common;

import jakarta.servlet.http.HttpServletResponse;
import lombok.RequiredArgsConstructor;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Component;
import tools.jackson.databind.json.JsonMapper;

import java.io.IOException;
import java.nio.charset.StandardCharsets;

/** 컨트롤러 밖(보안 필터·엔트리포인트)에서도 같은 오류 형식으로 응답을 쓴다. */
@Component
@RequiredArgsConstructor
public class ErrorResponseWriter {

	private final JsonMapper json;

	public void write(HttpServletResponse response, ErrorCode code) throws IOException {
		response.setStatus(code.getStatus().value());
		response.setContentType(MediaType.APPLICATION_JSON_VALUE);
		response.setCharacterEncoding(StandardCharsets.UTF_8.name());
		response.getWriter().write(json.writeValueAsString(ErrorResponse.of(code)));
	}
}
