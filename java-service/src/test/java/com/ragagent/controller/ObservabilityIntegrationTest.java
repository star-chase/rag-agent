package com.ragagent.controller;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyList;
import static org.mockito.Mockito.when;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.header;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.ragagent.agent.llm.LlmClient;
import com.ragagent.config.RagProperties;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.UUID;
import okhttp3.mockwebserver.MockResponse;
import okhttp3.mockwebserver.MockWebServer;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.actuate.observability.AutoConfigureObservability;
import org.springframework.boot.test.autoconfigure.web.servlet.AutoConfigureMockMvc;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.data.redis.core.RedisCallback;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.data.redis.core.ValueOperations;
import org.springframework.data.redis.core.script.RedisScript;
import org.springframework.http.HttpHeaders;
import org.springframework.http.MediaType;
import org.springframework.test.context.ActiveProfiles;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;
import org.springframework.test.context.bean.override.mockito.MockitoBean;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.MvcResult;

/**
 * P0-2 全链路可观测性集成测试：
 * - /actuator/prometheus 指标输出与非 dev 安全边界；
 * - 问答自动写入 qa_traces 并支持按 X-Request-Id 精准回溯；
 * - POST /api/v1/messages/{id}/feedback 幂等更新、跨租户 404 隔离与 Badcase 筛选闭环。
 */
@SpringBootTest
@AutoConfigureMockMvc
@AutoConfigureObservability
@ActiveProfiles("test")
class ObservabilityIntegrationTest {

    private static MockWebServer mockAiServer;

    @Autowired private MockMvc mockMvc;
    @Autowired private ObjectMapper objectMapper;
    @Autowired private RagProperties ragProperties;

    @MockitoBean private StringRedisTemplate redisTemplate;
    @MockitoBean private ValueOperations<String, String> valueOperations;
    @MockitoBean private LlmClient llmClient;

    @BeforeAll
    static void startMockAi() throws IOException {
        mockAiServer = new MockWebServer();
        mockAiServer.start();
    }

    @AfterAll
    static void stopMockAi() throws IOException {
        if (mockAiServer != null) {
            mockAiServer.shutdown();
        }
    }

    @DynamicPropertySource
    static void overrideProps(DynamicPropertyRegistry registry) {
        registry.add("rag.ai.base-url", () -> mockAiServer.url("/").toString());
    }

    @BeforeEach
    @SuppressWarnings("unchecked")
    void setUpMocks() {
        when(redisTemplate.opsForValue()).thenReturn(valueOperations);
        when(valueOperations.get(any())).thenReturn(null);
        when(redisTemplate.execute(any(RedisScript.class), anyList(), any(), any(), any(), any())).thenReturn(1L);
        when(redisTemplate.execute(any(RedisCallback.class))).thenReturn("PONG");
        when(llmClient.modelName()).thenReturn("mock-llm");
    }

    private String registerAndLogin(String prefix) throws Exception {
        String email = prefix + "-" + UUID.randomUUID().toString().substring(0, 8) + "@example.com";
        mockMvc.perform(post("/api/v1/auth/register")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"email\":\"" + email + "\",\"password\":\"password123\",\"name\":\"Obs\"}"))
                .andExpect(status().isCreated());
        MvcResult login = mockMvc.perform(post("/api/v1/auth/login")
                        .contentType(MediaType.APPLICATION_FORM_URLENCODED)
                        .param("username", email)
                        .param("password", "password123"))
                .andExpect(status().isOk())
                .andReturn();
        return "Bearer " + objectMapper.readTree(login.getResponse().getContentAsString()).get("access_token").asText();
    }

    @Test
    void qaTraceFeedbackAndTenantIsolationEndToEnd() throws Exception {
        String tokenA = registerAndLogin("obs-a");
        String tokenB = registerAndLogin("obs-b");

        MvcResult kbRes = mockMvc.perform(post("/api/v1/knowledge-bases")
                        .header(HttpHeaders.AUTHORIZATION, tokenA)
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"name\":\"可观测库\"}"))
                .andExpect(status().isCreated())
                .andReturn();
        long kbId = objectMapper.readTree(kbRes.getResponse().getContentAsString()).get("id").asLong();

        MvcResult convRes = mockMvc.perform(post("/api/v1/conversations")
                        .header(HttpHeaders.AUTHORIZATION, tokenA)
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"knowledge_base_id\":" + kbId + "}"))
                .andExpect(status().isCreated())
                .andReturn();
        long convId = objectMapper.readTree(convRes.getResponse().getContentAsString()).get("id").asLong();

        mockAiServer.enqueue(new MockResponse()
                .setHeader("Content-Type", "application/json")
                .setBody("""
                        {
                          "answer": "报销需在 30 天内提交 [1]。",
                          "sources": [{"chunk_id": 11, "document_id": 5, "filename": "expense.md", "score": 0.91}],
                          "refused": false,
                          "rewrite_applied": true,
                          "rewritten_query": "差旅报销时限",
                          "model": "fallback-model",
                          "model_target": "fallback",
                          "fallback_used": true,
                          "rerank_fallback": false,
                          "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
                          "timings_ms": {"retrieval_ms": 22, "rerank_ms": 48, "ttft_ms": 180, "llm_ms": 420, "total_ms": 500}
                        }
                        """));

        String reqId = "trace-e2e-" + UUID.randomUUID().toString().substring(0, 8);
        mockMvc.perform(post("/api/v1/conversations/" + convId + "/ask")
                        .header(HttpHeaders.AUTHORIZATION, tokenA)
                        .header("X-Request-Id", reqId)
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"question\":\"报销多久内交？\"}"))
                .andExpect(status().isOk())
                .andExpect(header().string("X-Request-Id", reqId));

        // 1) 按 X-Request-Id 精确查出完整 Trace
        MvcResult traceRes = mockMvc.perform(get("/api/v1/traces/" + reqId)
                        .header(HttpHeaders.AUTHORIZATION, tokenA))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.request_id").value(reqId))
                .andExpect(jsonPath("$.path").value("rag"))
                .andExpect(jsonPath("$.rewritten_query").value("差旅报销时限"))
                .andExpect(jsonPath("$.model").value("fallback-model"))
                .andExpect(jsonPath("$.fallback_used").value(true))
                .andExpect(jsonPath("$.total_tokens").value(150))
                .andExpect(jsonPath("$.retrieval_ms").value(22))
                .andExpect(jsonPath("$.rerank_ms").value(48))
                .andExpect(jsonPath("$.retrieved_chunks[0].filename").value("expense.md"))
                .andReturn();
        JsonNode traceJson = objectMapper.readTree(traceRes.getResponse().getContentAsString(StandardCharsets.UTF_8));
        long assistantMsgId = traceJson.get("message_id").asLong();

        // 2) 跨租户 B 查 A 的 Trace 与提交反馈均返回 404
        mockMvc.perform(get("/api/v1/traces/" + reqId).header(HttpHeaders.AUTHORIZATION, tokenB))
                .andExpect(status().isNotFound());
        mockMvc.perform(post("/api/v1/messages/" + assistantMsgId + "/feedback")
                        .header(HttpHeaders.AUTHORIZATION, tokenB)
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"rating\":\"down\",\"reason_code\":\"hallucination\"}"))
                .andExpect(status().isNotFound());

        // 3) A 提交点踩反馈，随后幂等修改原因
        mockMvc.perform(post("/api/v1/messages/" + assistantMsgId + "/feedback")
                        .header(HttpHeaders.AUTHORIZATION, tokenA)
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"rating\":\"down\",\"reason_code\":\"bad_citation\",\"comment\":\"引用不对\"}"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.rating").value("down"))
                .andExpect(jsonPath("$.reason_code").value("bad_citation"));

        mockMvc.perform(post("/api/v1/messages/" + assistantMsgId + "/feedback")
                        .header(HttpHeaders.AUTHORIZATION, tokenA)
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"rating\":\"down\",\"reason_code\":\"hallucination\",\"comment\":\"更新原因\"}"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.reason_code").value("hallucination"));

        // 4) 按 rating=down + fallback_used=true 筛选 Badcase
        mockMvc.perform(get("/api/v1/traces")
                        .param("rating", "down")
                        .param("fallback_used", "true")
                        .header(HttpHeaders.AUTHORIZATION, tokenA))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$[0].request_id").value(reqId))
                .andExpect(jsonPath("$[0].feedback.rating").value("down"))
                .andExpect(jsonPath("$[0].feedback.reason_code").value("hallucination"));
    }

    @Test
    void prometheusEndpointExposesMetricsAndHonorsInternalTokenBoundary() throws Exception {
        // test 环境默认允许抓取，检查核心指标存在
        MvcResult res = mockMvc.perform(get("/actuator/prometheus"))
                .andExpect(status().isOk())
                .andReturn();
        String body = res.getResponse().getContentAsString(StandardCharsets.UTF_8);
        assertThat(body).contains("hikaricp_connections_active");

        // 显式开启鉴权开关：无 token 401，带正确 X-Internal-Token 200
        ragProperties.getObservability().setMetricsRequireInternalToken(true);
        try {
            mockMvc.perform(get("/actuator/prometheus"))
                    .andExpect(status().isUnauthorized());
            mockMvc.perform(get("/actuator/prometheus")
                            .header("X-Internal-Token", ragProperties.getAi().getInternalToken()))
                    .andExpect(status().isOk());
        } finally {
            ragProperties.getObservability().setMetricsRequireInternalToken(null);
        }
    }
}
