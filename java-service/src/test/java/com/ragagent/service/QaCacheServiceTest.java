package com.ragagent.service;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.anyList;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;
import com.ragagent.client.PythonAiClient;
import com.ragagent.config.RagProperties;
import com.ragagent.dto.InternalAiDtos.ContextualizeResponse;
import com.ragagent.dto.InternalAiDtos.HistoryTurn;
import com.ragagent.service.QaCacheService.ResolvedQuery;
import java.util.List;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.data.redis.core.StringRedisTemplate;

class QaCacheServiceTest {

    private StringRedisTemplate redisTemplate;
    private PythonAiClient pythonAiClient;
    private QaCacheService cacheService;

    @BeforeEach
    void setUp() {
        redisTemplate = mock(StringRedisTemplate.class);
        pythonAiClient = mock(PythonAiClient.class);
        cacheService = new QaCacheService(redisTemplate, pythonAiClient, new ObjectMapper(), new RagProperties());
    }

    @Test
    void singleTurnSkipsContextualizeRpc() {
        ResolvedQuery resolved = cacheService.resolveQueryAndCacheKey(7L, "年假有几天？", List.of());
        assertThat(resolved.retrievalQuery()).isEqualTo("年假有几天？");
        assertThat(resolved.cacheKey()).startsWith("qa:7:");
        assertThat(resolved.cacheKey()).doesNotContain(":ctx:").doesNotContain(":hist:");
        verify(pythonAiClient, never()).contextualize(anyString(), anyList());
    }

    @Test
    void multiTurnFollowupUsesContextualizedKeyWhenRewritten() {
        List<HistoryTurn> history = List.of(
                new HistoryTurn("user", "年假有几天？"),
                new HistoryTurn("assistant", "入职满一年有 5 天年假。")
        );
        when(pythonAiClient.contextualize("那怎么申请？", history))
                .thenReturn(new ContextualizeResponse(true, "年假怎么申请？"));

        ResolvedQuery resolved = cacheService.resolveQueryAndCacheKey(7L, "那怎么申请？", history);
        assertThat(resolved.retrievalQuery()).isEqualTo("年假怎么申请？");
        assertThat(resolved.cacheKey()).startsWith("qa:7:ctx:");
    }

    @Test
    void multiTurnFollowupFallsBackToIsolatedHistoryFingerprint() {
        List<HistoryTurn> leaveHistory = List.of(new HistoryTurn("user", "年假有几天？"));
        List<HistoryTurn> travelHistory = List.of(new HistoryTurn("user", "出差报销标准是多少？"));
        when(pythonAiClient.contextualize("怎么申请？", leaveHistory))
                .thenReturn(new ContextualizeResponse(true, null));
        when(pythonAiClient.contextualize("怎么申请？", travelHistory))
                .thenReturn(new ContextualizeResponse(true, null));

        ResolvedQuery r1 = cacheService.resolveQueryAndCacheKey(7L, "怎么申请？", leaveHistory);
        ResolvedQuery r2 = cacheService.resolveQueryAndCacheKey(7L, "怎么申请？", travelHistory);

        assertThat(r1.cacheKey()).startsWith("qa:7:hist:");
        assertThat(r2.cacheKey()).startsWith("qa:7:hist:");
        assertThat(r1.cacheKey()).isNotEqualTo(r2.cacheKey());
    }

    @Test
    void historyFingerprintMatchesPythonCompactJsonGoldenVector() {
        List<HistoryTurn> history = List.of(
                new HistoryTurn("user", "  年假有几天？ "),
                new HistoryTurn("assistant", "入职满一年有 5 天年假。")
        );
        // 与 Python json.dumps(..., ensure_ascii=False, sort_keys=True, separators=(",", ":")) 生成的 MD5 前 12 位一致
        assertThat(cacheService.historyFingerprint(history)).isEqualTo("243ba5f08ff9");

        // 即使注入的 ObjectMapper 开启了缩进美化，canonicalMapper 仍输出紧凑 JSON
        ObjectMapper prettyMapper = new ObjectMapper().enable(SerializationFeature.INDENT_OUTPUT);
        QaCacheService prettyService = new QaCacheService(redisTemplate, pythonAiClient, prettyMapper, new RagProperties());
        assertThat(prettyService.historyFingerprint(history)).isEqualTo("243ba5f08ff9");
    }
}
