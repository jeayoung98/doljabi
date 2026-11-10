package com.doljabi.gym;

import org.springframework.data.jpa.repository.JpaRepository;

import java.util.List;
import java.util.Optional;

public interface GymRepository extends JpaRepository<Gym, Long> {

	List<Gym> findAllByActiveTrue();

	Optional<Gym> findByIdAndActiveTrue(Long id);
}
