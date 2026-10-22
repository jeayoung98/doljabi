package com.doljabi.analysis;

import com.doljabi.auth.AuthUser;
import com.doljabi.auth.OnboardingRequired;
import com.doljabi.common.ApiResponse;
import lombok.RequiredArgsConstructor;
import org.springframework.security.core.annotation.AuthenticationPrincipal;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;
import tools.jackson.databind.JsonNode;

@RestController
@RequestMapping("/api/v1/attempts/{attemptId}/analyses")
@RequiredArgsConstructor
@OnboardingRequired
public class AnalysisController {

	private final AnalysisService analysisService;

	/** poseFrames·holdMap 은 AI 확정 전 임시 스키마라 JSON 그대로 받는다. 둘 다 선택. */
	public record AnalyzeRequest(JsonNode poseFrames, JsonNode holdMap) {
	}

	/** 601. 다음 자세 분석 요청 (동기, AI 10초 타임아웃). 기록에서 재요청도 같은 API. */
	@PostMapping
	public ApiResponse<AnalysisService.View> analyze(@AuthenticationPrincipal AuthUser auth,
			@PathVariable Long attemptId, @RequestBody(required = false) AnalyzeRequest req) {
		AnalysisService.View view = analysisService.request(auth.userId(), attemptId,
				req == null ? null : req.poseFrames(), req == null ? null : req.holdMap());
		return ApiResponse.ok("분석이 완료되었습니다.", view);
	}

	/** 602. 최근 분석 결과 조회 */
	@GetMapping("/latest")
	public ApiResponse<AnalysisService.View> latest(@AuthenticationPrincipal AuthUser auth, @PathVariable Long attemptId) {
		return ApiResponse.ok("조회에 성공했습니다.", analysisService.latest(auth.userId(), attemptId));
	}
}
