package com.doljabi.user;

import org.springframework.data.jpa.repository.JpaRepository;

import java.util.Optional;

public interface UserConsentRepository extends JpaRepository<UserConsent, Long> {

	Optional<UserConsent> findTopByUserIdAndConsentTypeOrderByAgreedAtDesc(Long userId, ConsentType type);

	void deleteByUserId(Long userId);
}
