package com.doljabi.user;

import com.doljabi.bodyprofile.BodyProfileRepository;
import com.doljabi.common.ApiException;
import com.doljabi.common.ErrorCode;
import lombok.RequiredArgsConstructor;
import org.springframework.dao.DataIntegrityViolationException;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.time.Duration;
import java.time.Instant;
import java.util.regex.Pattern;

@Service
@RequiredArgsConstructor
@Transactional
public class UserService {

	/** 앞뒤 공백 제거 후 2~12자, 한글·영문·숫자·밑줄만 */
	private static final Pattern NICKNAME = Pattern.compile("^[가-힣A-Za-z0-9_]{2,12}$");

	private final UserRepository userRepository;
	private final UserConsentRepository consentRepository;
	private final BodyProfileRepository bodyProfileRepository;

	public record LoginResult(User user, boolean isNewUser, boolean restored) {
	}

	/** Google sub 로 회원을 찾아 없으면 만들고, 탈퇴 유예면 복구한다. (로그인 API 처리 순서 3~6) */
	public LoginResult loginOrSignUp(String googleSub, String email) {
		User user = userRepository.findByGoogleSub(googleSub).orElse(null);
		if (user == null) {
			return new LoginResult(userRepository.save(User.signUp(googleSub, email)), true, false);
		}
		boolean restored = false;
		switch (user.getStatus()) {
			case WITHDRAW_PENDING -> {
				user.restore();
				restored = true;
			}
			case DELETED -> {
				// 30일 삭제가 아직 안 돈 DELETED 행은 지우고 새 회원으로 만든다 (google_sub 가 UNIQUE 라 행을 겹칠 수 없다)
				userRepository.delete(user);
				userRepository.flush();
				return new LoginResult(userRepository.save(User.signUp(googleSub, email)), true, false);
			}
			default -> {
			}
		}
		if (email != null) {
			user.updateEmail(email);
		}
		return new LoginResult(user, false, restored);
	}

	public User getUser(Long userId) {
		return userRepository.findById(userId).orElseThrow(() -> new ApiException(ErrorCode.UNAUTHORIZED));
	}

	/** 트랜잭션 밖(AuthService)에서 부를 때 쓰는 버전. */
	public OnboardingStatus onboardingStatusOf(Long userId) {
		return onboardingStatus(getUser(userId));
	}

	/** 온보딩 상태를 계산하고 users.onboarding_completed 도 맞춘다. */
	public OnboardingStatus onboardingStatus(User user) {
		boolean nicknameSet = user.getNickname() != null;
		boolean consentDone = latestAgreed(user.getId(), ConsentType.BODY_INFO)
				&& latestAgreed(user.getId(), ConsentType.VIDEO_STORAGE);
		boolean bodyProfileDone = bodyProfileRepository.existsById(user.getId());
		OnboardingStatus status = OnboardingStatus.of(nicknameSet, consentDone, bodyProfileDone);
		user.markOnboarding(status.completed());
		return status;
	}

	private boolean latestAgreed(Long userId, ConsentType type) {
		return consentRepository.findTopByUserIdAndConsentTypeOrderByAgreedAtDesc(userId, type)
				.map(UserConsent::isAgreed)
				.orElse(false);
	}

	public record NicknameCheck(String nickname, boolean available, String reason) {
	}

	/** 닉네임 중복 확인. 형식 위반·중복도 200 으로 내려주므로 예외 대신 결과 객체를 돌려준다. */
	@Transactional(readOnly = true)
	public NicknameCheck checkNickname(Long userId, String raw) {
		String nickname = raw == null ? "" : raw.strip();
		if (!NICKNAME.matcher(nickname).matches()) {
			return new NicknameCheck(nickname, false, "INVALID_FORMAT");
		}
		if (userRepository.existsNicknameTakenByOther(nickname, userId)) {
			return new NicknameCheck(nickname, false, "DUPLICATED");
		}
		return new NicknameCheck(nickname, true, null);
	}

	/** 닉네임 등록·변경. 돌려주는 값은 온보딩 완료 여부. */
	public OnboardingStatus changeNickname(Long userId, String raw) {
		String nickname = raw == null ? "" : raw.strip();
		if (!NICKNAME.matcher(nickname).matches()) {
			throw new ApiException(ErrorCode.INVALID_NICKNAME);
		}
		User user = getUser(userId);
		if (!nickname.equals(user.getNickname())) {
			if (userRepository.existsNicknameTakenByOther(nickname, userId)) {
				throw new ApiException(ErrorCode.NICKNAME_DUPLICATED);
			}
			user.changeNickname(nickname);
			try {
				userRepository.flush();   // UNIQUE 인덱스 위반(동시 요청)도 같은 코드로 바꾸기 위해 지금 반영한다
			}
			catch (DataIntegrityViolationException e) {
				throw new ApiException(ErrorCode.NICKNAME_DUPLICATED);
			}
		}
		return onboardingStatus(user);
	}

	public static final Duration WITHDRAW_GRACE = Duration.ofDays(30);

	public record WithdrawResult(Instant withdrawRequestedAt, Instant scheduledDeleteAt) {
	}

	/** 205. 탈퇴 요청. 이미 유예 중이면 그 시각 그대로 200 (멱등). 토큰 폐기는 커밋 뒤 호출자가 한다. */
	public WithdrawResult withdraw(Long userId) {
		User user = getUser(userId);
		if (user.getStatus() != UserStatus.WITHDRAW_PENDING) {
			user.requestWithdraw(Instant.now());
		}
		Instant at = user.getWithdrawRequestedAt();
		return new WithdrawResult(at, at.plus(WITHDRAW_GRACE));
	}

	public record ConsentResult(Instant agreedAt, boolean onboardingCompleted) {
	}

	/** 두 항목 모두 true 여야 저장한다. 이력으로 쌓는다. */
	public ConsentResult saveConsents(Long userId, String version, boolean bodyInfo, boolean videoStorage) {
		if (!bodyInfo || !videoStorage) {
			throw new ApiException(ErrorCode.CONSENT_REQUIRED);
		}
		User user = getUser(userId);
		Instant now = Instant.now();
		consentRepository.save(UserConsent.of(userId, ConsentType.BODY_INFO, version, true, now));
		consentRepository.save(UserConsent.of(userId, ConsentType.VIDEO_STORAGE, version, true, now));
		return new ConsentResult(now, onboardingStatus(user).completed());
	}
}
