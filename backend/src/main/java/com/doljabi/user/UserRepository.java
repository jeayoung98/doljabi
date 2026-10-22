package com.doljabi.user;

import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Query;

import java.time.Instant;
import java.util.List;
import java.util.Optional;

public interface UserRepository extends JpaRepository<User, Long> {

	Optional<User> findByGoogleSub(String googleSub);

	/** 닉네임 중복 검사: 대소문자 무시, DELETED 회원 제외, 본인 제외 */
	@Query("""
			select count(u) > 0 from User u
			where lower(u.nickname) = lower(:nickname)
			  and u.status <> com.doljabi.user.UserStatus.DELETED
			  and u.id <> :excludeUserId
			""")
	boolean existsNicknameTakenByOther(String nickname, Long excludeUserId);

	/** 탈퇴 30일 경과 회원 (스케줄러) */
	@Query("select u.id from User u where u.status = com.doljabi.user.UserStatus.WITHDRAW_PENDING and u.withdrawRequestedAt <= :cutoff")
	List<Long> findWithdrawExpiredIds(Instant cutoff);
}
