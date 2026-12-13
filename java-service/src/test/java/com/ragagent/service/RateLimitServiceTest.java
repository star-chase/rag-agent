package com.ragagent.service;

import static org.assertj.core.api.Assertions.assertThatCode;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyList;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import com.ragagent.common.ApiException;
import com.ragagent.config.RagProperties;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.data.redis.RedisConnectionFailureException;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.data.redis.core.script.RedisScript;
import org.springframework.http.HttpStatus;

class RateLimitServiceTest {

    private StringRedisTemplate redisTemplate;
    private RateLimitService rateLimitService;

    @BeforeEach
    void setUp() {
        redisTemplate = mock(StringRedisTemplate.class);
        RagProperties props = new RagProperties();
        props.setRateLimitPerMinute(5);
        rateLimitService = new RateLimitService(redisTemplate, props);
    }

    @Test
    @SuppressWarnings("unchecked")
    void allowsWhenLuaReturnsOne() {
        when(redisTemplate.execute(any(RedisScript.class), anyList(), any(), any(), any(), any())).thenReturn(1L);
        assertThatCode(() -> rateLimitService.checkRateLimit(1L)).doesNotThrowAnyException();
    }

    @Test
    @SuppressWarnings("unchecked")
    void throws429WhenLuaReturnsZero() {
        when(redisTemplate.execute(any(RedisScript.class), anyList(), any(), any(), any(), any())).thenReturn(0L);
        assertThatThrownBy(() -> rateLimitService.checkRateLimit(1L))
                .isInstanceOf(ApiException.class)
                .extracting("status")
                .isEqualTo(HttpStatus.TOO_MANY_REQUESTS);
    }

    @Test
    @SuppressWarnings("unchecked")
    void failsOpenWhenRedisUnavailable() {
        when(redisTemplate.execute(any(RedisScript.class), anyList(), any(), any(), any(), any()))
                .thenThrow(new RedisConnectionFailureException("redis down"));
        assertThatCode(() -> rateLimitService.checkRateLimit(1L)).doesNotThrowAnyException();
    }

    @Test
    @SuppressWarnings("unchecked")
    void usesIsolatedBucketsAndLimitsForChatActionAndRead() {
        when(redisTemplate.execute(any(RedisScript.class), anyList(), any(), any(), any(), any())).thenReturn(1L);

        rateLimitService.checkRateLimit(7L);
        rateLimitService.checkActionRateLimit(7L);
        rateLimitService.checkReadRateLimit(7L);

        org.mockito.Mockito.verify(redisTemplate).execute(
                any(RedisScript.class), org.mockito.ArgumentMatchers.eq(java.util.List.of("ratelimit:7")),
                any(), org.mockito.ArgumentMatchers.eq("60"), org.mockito.ArgumentMatchers.eq("5"), any());
        org.mockito.Mockito.verify(redisTemplate).execute(
                any(RedisScript.class), org.mockito.ArgumentMatchers.eq(java.util.List.of("ratelimit:action:7")),
                any(), org.mockito.ArgumentMatchers.eq("60"), org.mockito.ArgumentMatchers.eq("5"), any());
        org.mockito.Mockito.verify(redisTemplate).execute(
                any(RedisScript.class), org.mockito.ArgumentMatchers.eq(java.util.List.of("ratelimit:read:7")),
                any(), org.mockito.ArgumentMatchers.eq("60"), org.mockito.ArgumentMatchers.eq("120"), any());
    }
}
