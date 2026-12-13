package com.ragagent.service;

import com.ragagent.common.ApiException;
import com.ragagent.config.RagProperties;
import java.util.List;
import java.util.UUID;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.core.io.ClassPathResource;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.data.redis.core.script.DefaultRedisScript;
import org.springframework.scripting.support.ResourceScriptSource;
import org.springframework.stereotype.Service;

/**
 * 滑动窗口限流服务：Redis ZSET + 原子 Lua 脚本，Redis 不可用时降级放行（fail-open）。
 */
@Service
public class RateLimitService {

    private static final Logger log = LoggerFactory.getLogger(RateLimitService.class);
    private static final int WINDOW_SECONDS = 60;

    private final StringRedisTemplate redisTemplate;
    private final int defaultLimit;
    private final DefaultRedisScript<Long> slidingWindowScript;

    public RateLimitService(StringRedisTemplate redisTemplate, RagProperties properties) {
        this.redisTemplate = redisTemplate;
        this.defaultLimit = properties.getRateLimitPerMinute();
        this.slidingWindowScript = new DefaultRedisScript<>();
        this.slidingWindowScript.setScriptSource(new ResourceScriptSource(new ClassPathResource("lua/sliding_window.lua")));
        this.slidingWindowScript.setResultType(Long.class);
    }

    public void checkRateLimit(Long userId) {
        checkRateLimit(userId, null, defaultLimit);
    }

    public void checkRateLimit(Long userId, int limit) {
        checkRateLimit(userId, null, limit);
    }

    /** 写操作确认/取消使用独立限流桶，避免与 LLM 对话互相挤占额度。 */
    public void checkActionRateLimit(Long userId) {
        checkRateLimit(userId, "action", defaultLimit);
    }

    /** 只读查询（如轮询 Agent 运行状态）使用独立高额度限流桶，避免前端轮询耗尽对话额度。 */
    public void checkReadRateLimit(Long userId) {
        checkRateLimit(userId, "read", Math.max(defaultLimit * 4, 120));
    }

    public void checkRateLimit(Long userId, String scope, int limit) {
        double nowSeconds = System.currentTimeMillis() / 1000.0;
        String key = (scope == null || scope.isBlank())
                ? "ratelimit:" + userId
                : "ratelimit:" + scope + ":" + userId;
        String member = nowSeconds + ":" + UUID.randomUUID().toString().replace("-", "");

        Long allowed;
        try {
            allowed = redisTemplate.execute(
                    slidingWindowScript,
                    List.of(key),
                    String.valueOf(nowSeconds),
                    String.valueOf(WINDOW_SECONDS),
                    String.valueOf(limit),
                    member
            );
        } catch (RuntimeException ex) {
            log.warn("Rate limit Redis unavailable, allow request for user {}: {}", userId, ex.getMessage());
            return;
        }
        if (allowed != null && allowed == 0L) {
            throw ApiException.tooManyRequests("请求过于频繁，每分钟最多 " + limit + " 次");
        }
    }
}
