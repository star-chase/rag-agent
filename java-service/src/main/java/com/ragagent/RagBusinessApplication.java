package com.ragagent;

import com.ragagent.config.AgentProperties;
import com.ragagent.config.RagProperties;
import org.mybatis.spring.annotation.MapperScan;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.boot.context.properties.EnableConfigurationProperties;
import org.springframework.scheduling.annotation.EnableScheduling;

@SpringBootApplication
@EnableScheduling
@MapperScan("com.ragagent.mapper")
@EnableConfigurationProperties({RagProperties.class, AgentProperties.class})
public class RagBusinessApplication {

    public static void main(String[] args) {
        SpringApplication.run(RagBusinessApplication.class, args);
    }
}
