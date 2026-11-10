package com.doljabi;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.boot.context.properties.ConfigurationPropertiesScan;
import org.springframework.scheduling.annotation.EnableScheduling;

@SpringBootApplication
@ConfigurationPropertiesScan   // application.yml 의 doljabi.* 를 DoljabiProperties 로 읽는다
@EnableScheduling              // @Scheduled (탈퇴 30일 삭제 등) 활성화
public class DoljabiApplication {

	public static void main(String[] args) {
		SpringApplication.run(DoljabiApplication.class, args);
	}

}
