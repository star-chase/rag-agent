package com.ragagent.service;

import com.ragagent.client.PythonAiClient;
import com.ragagent.dto.InternalAiDtos.InternalHealthResponse;
import java.time.Instant;
import java.util.LinkedHashMap;
import java.util.Map;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.data.redis.connection.RedisConnection;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Service;

@Service
public class HealthService {

    private static final Logger log = LoggerFactory.getLogger(HealthService.class);

    private final JdbcTemplate jdbcTemplate;
    private final StringRedisTemplate redisTemplate;
    private final PythonAiClient pythonAiClient;

    public HealthService(
            JdbcTemplate jdbcTemplate,
            StringRedisTemplate redisTemplate,
            PythonAiClient pythonAiClient
    ) {
        this.jdbcTemplate = jdbcTemplate;
        this.redisTemplate = redisTemplate;
        this.pythonAiClient = pythonAiClient;
    }

    public Map<String, Object> check() {
        Map<String, String> checks = new LinkedHashMap<>();
        checks.put("db", "ok");
        checks.put("redis", "ok");
        checks.put("ai_service", "ok");

        try {
            jdbcTemplate.queryForObject("SELECT 1", Integer.class);
        } catch (Exception ex) {
            log.warn("DB health check failed: {}", ex.getMessage());
            checks.put("db", "error");
        }

        try {
            String pong = redisTemplate.execute(RedisConnection::ping);
            if (pong == null || pong.isBlank()) {
                checks.put("redis", "error");
            }
        } catch (Exception ex) {
            log.warn("Redis health check failed: {}", ex.getMessage());
            checks.put("redis", "error");
        }

        Map<String, Object> aiInfo = null;
        try {
            InternalHealthResponse aiHealth = pythonAiClient.health();
            if (aiHealth == null || !"ok".equalsIgnoreCase(aiHealth.status())) {
                checks.put("ai_service", "degraded");
            }
            if (aiHealth != null) {
                aiInfo = aiHealth.aiConfig();
            }
        } catch (Exception ex) {
            log.warn("Python AI service health check failed: {}", ex.getMessage());
            checks.put("ai_service", "error");
        }

        boolean allOk = checks.values().stream().allMatch("ok"::equals);
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("status", allOk ? "ok" : "degraded");
        result.put("checks", checks);
        result.put("service", "java-business-layer");
        if (aiInfo != null) {
            result.put("ai_info", aiInfo);
        }
        result.put("time", Instant.now().toString());
        return result;
    }
}
