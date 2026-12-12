package com.ragagent.controller;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyList;
import static org.mockito.Mockito.when;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.ragagent.agent.AgentActionService;
import com.ragagent.agent.llm.LlmClient;
import com.ragagent.agent.tool.ToolContext;
import com.ragagent.common.ApiException;
import com.ragagent.dto.AgentDtos.ActionResultOut;
import com.ragagent.entity.AuditLogEntity;
import com.ragagent.entity.DocumentEntity;
import com.ragagent.mapper.AuditLogMapper;
import com.ragagent.mapper.DocumentMapper;
import com.ragagent.service.DocumentService;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import okhttp3.mockwebserver.Dispatcher;
import okhttp3.mockwebserver.MockResponse;
import okhttp3.mockwebserver.MockWebServer;
import okhttp3.mockwebserver.RecordedRequest;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.AutoConfigureMockMvc;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.data.redis.core.RedisCallback;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.data.redis.core.ValueOperations;
import org.springframework.data.redis.core.script.RedisScript;
import org.springframework.http.HttpHeaders;
import org.springframework.http.MediaType;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.test.context.ActiveProfiles;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;
import org.springframework.test.context.bean.override.mockito.MockitoBean;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.MvcResult;

/**
 * 写操作并发回归（review 🟡-2）：REST 重试与 Agent 确认竞争同一失败文档、同一 token 并发确认。
 *
 * <p>默认跑 H2；设置环境变量 AGENT_IT_PG_URL（以及 AGENT_IT_PG_USER / AGENT_IT_PG_PASSWORD）后改连真实 PostgreSQL
 * （库结构须已由 Alembic 迁移到 head，不执行 schema-test.sql）。
 */
@SpringBootTest
@AutoConfigureMockMvc
@ActiveProfiles("test")
class AgentConcurrencyIntegrationTest {

    private static final int ROUNDS = 10;
    private static final Pattern INGEST_PATH = Pattern.compile("/internal/v1/ingest/documents/(\\d+)");
    private static MockWebServer mockAiServer;
    private static final Map<Long, AtomicInteger> INGESTS = new ConcurrentHashMap<>();

    @Autowired private MockMvc mockMvc;
    @Autowired private ObjectMapper objectMapper;
    @Autowired private DocumentMapper documentMapper;
    @Autowired private AuditLogMapper auditLogMapper;
    @Autowired private DocumentService documentService;
    @Autowired private AgentActionService agentActionService;
    @Autowired private JdbcTemplate jdbcTemplate;

    @MockitoBean private StringRedisTemplate redisTemplate;
    @MockitoBean private ValueOperations<String, String> valueOperations;
    @MockitoBean private LlmClient llmClient;

    @BeforeAll
    static void startMockAi() throws IOException {
        mockAiServer = new MockWebServer();
        mockAiServer.setDispatcher(new Dispatcher() {
            @Override
            public MockResponse dispatch(RecordedRequest request) {
                Matcher m = INGEST_PATH.matcher(request.getPath() == null ? "" : request.getPath());
                if (m.find()) {
                    long docId = Long.parseLong(m.group(1));
                    INGESTS.computeIfAbsent(docId, k -> new AtomicInteger()).incrementAndGet();
                    return new MockResponse().setResponseCode(202).setHeader("Content-Type", "application/json")
                            .setBody("{\"document_id\": " + docId + ", \"mode\": \"async\", \"status\": \"queued\", \"task_id\": \"t\", \"chunk_count\": 0}");
                }
                return new MockResponse().setResponseCode(404);
            }
        });
        mockAiServer.start();
    }

    @AfterAll
    static void stopMockAi() throws IOException {
        if (mockAiServer != null) {
            mockAiServer.shutdown();
        }
    }

    @DynamicPropertySource
    static void props(DynamicPropertyRegistry registry) {
        registry.add("rag.ai.base-url", () -> mockAiServer.url("/").toString());
        String pgUrl = System.getenv("AGENT_IT_PG_URL");
        if (pgUrl != null && !pgUrl.isBlank()) {
            registry.add("spring.datasource.url", () -> pgUrl);
            registry.add("spring.datasource.driver-class-name", () -> "org.postgresql.Driver");
            registry.add("spring.datasource.username", () -> System.getenv().getOrDefault("AGENT_IT_PG_USER", "rag"));
            registry.add("spring.datasource.password", () -> System.getenv().getOrDefault("AGENT_IT_PG_PASSWORD", ""));
            registry.add("spring.sql.init.mode", () -> "never");
        }
    }

    @BeforeEach
    @SuppressWarnings("unchecked")
    void stubs() {
        when(redisTemplate.opsForValue()).thenReturn(valueOperations);
        when(valueOperations.get(any())).thenReturn(null);
        when(redisTemplate.execute(any(RedisScript.class), anyList(), any(), any(), any(), any())).thenReturn(1L);
        when(redisTemplate.execute(any(RedisCallback.class))).thenReturn("PONG");
        when(llmClient.modelName()).thenReturn("mock-llm");
    }

    private record Owner(long userId, long kbId, long convId) {
    }

    private Owner newOwner() throws Exception {
        String email = "race-" + UUID.randomUUID().toString().substring(0, 8) + "@example.com";
        mockMvc.perform(post("/api/v1/auth/register").contentType(MediaType.APPLICATION_JSON)
                        .content("{\"email\":\"" + email + "\",\"password\":\"password123\",\"name\":\"R\"}"))
                .andExpect(status().isCreated());
        MvcResult login = mockMvc.perform(post("/api/v1/auth/login").contentType(MediaType.APPLICATION_FORM_URLENCODED)
                        .param("username", email).param("password", "password123"))
                .andExpect(status().isOk()).andReturn();
        String token = "Bearer " + objectMapper.readTree(login.getResponse().getContentAsString()).get("access_token").asText();
        MvcResult kb = mockMvc.perform(post("/api/v1/knowledge-bases").header(HttpHeaders.AUTHORIZATION, token)
                        .contentType(MediaType.APPLICATION_JSON).content("{\"name\":\"race\"}"))
                .andExpect(status().isCreated()).andReturn();
        long kbId = objectMapper.readTree(kb.getResponse().getContentAsString()).get("id").asLong();
        MvcResult conv = mockMvc.perform(post("/api/v1/conversations").header(HttpHeaders.AUTHORIZATION, token)
                        .contentType(MediaType.APPLICATION_JSON).content("{\"knowledge_base_id\":" + kbId + "}"))
                .andExpect(status().isCreated()).andReturn();
        long convId = objectMapper.readTree(conv.getResponse().getContentAsString()).get("id").asLong();
        Long userId = jdbcTemplate.queryForObject("SELECT id FROM users WHERE email = ?", Long.class, email);
        return new Owner(userId, kbId, convId);
    }

    private long insertFailedDoc(long kbId, String filename) {
        DocumentEntity d = new DocumentEntity();
        d.setKnowledgeBaseId(kbId);
        d.setFilename(filename);
        d.setStorageKey("kb_" + kbId + "/" + filename);
        d.setFileType("txt");
        d.setFileSize(10);
        d.setStatus(DocumentEntity.STATUS_FAILED);
        d.setErrorMessage("解析失败");
        d.setChunkCount(0);
        documentMapper.insert(d);
        return d.getId();
    }

    private long auditCount(long docId, String action) {
        return auditLogMapper.selectCount(new LambdaQueryWrapper<AuditLogEntity>()
                .eq(AuditLogEntity::getResourceId, docId).eq(AuditLogEntity::getAction, action));
    }

    private int ingests(long docId) {
        AtomicInteger n = INGESTS.get(docId);
        return n == null ? 0 : n.get();
    }

    @Test
    void restRetryAndAgentConfirmRaceHasExactlyOneWinner() throws Exception {
        Owner o = newOwner();
        ExecutorService pool = Executors.newFixedThreadPool(2);
        int restWins = 0;
        int confirmWins = 0;
        try {
            for (int round = 0; round < ROUNDS; round++) {
                long docId = insertFailedDoc(o.kbId(), "race-" + round + ".txt");
                String token = agentActionService.proposeRetry(
                        new ToolContext(o.userId(), o.convId(), o.kbId(), null, null), docId, null).actionToken();
                CyclicBarrier barrier = new CyclicBarrier(2);
                Future<String> rest = pool.submit(() -> {
                    barrier.await(5, TimeUnit.SECONDS);
                    try {
                        documentService.retryIngest(docId, o.userId());
                        return "won";
                    } catch (ApiException ex) {
                        return "conflict:" + ex.getStatus().value();
                    }
                });
                Future<String> confirm = pool.submit(() -> {
                    barrier.await(5, TimeUnit.SECONDS);
                    ActionResultOut r = agentActionService.confirm(o.userId(), token);
                    return r.status();
                });
                String restResult = rest.get(20, TimeUnit.SECONDS);
                String confirmResult = confirm.get(20, TimeUnit.SECONDS);
                boolean restWon = "won".equals(restResult);
                boolean confirmWon = "executed".equals(confirmResult);
                assertThat(restWon ^ confirmWon)
                        .as("round %d rest=%s confirm=%s", round, restResult, confirmResult).isTrue();
                if (!restWon) {
                    assertThat(restResult).isEqualTo("conflict:409");
                }
                if (!confirmWon) {
                    assertThat(confirmResult).isEqualTo("rejected");
                }
                // 只有赢家触发摄入：每轮恰好 1 次
                assertThat(ingests(docId)).as("round %d ingest count", round).isEqualTo(1);
                assertThat(auditCount(docId, "document.retry_ingest")).isEqualTo(confirmWon ? 1 : 0);
                assertThat(documentMapper.selectById(docId).getStatus()).isEqualTo(DocumentEntity.STATUS_PENDING);
                restWins += restWon ? 1 : 0;
                confirmWins += confirmWon ? 1 : 0;
            }
        } finally {
            pool.shutdownNow();
        }
        assertThat(restWins + confirmWins).isEqualTo(ROUNDS);
        System.out.printf("race rounds=%d rest_wins=%d confirm_wins=%d db=%s%n", ROUNDS, restWins, confirmWins,
                System.getenv("AGENT_IT_PG_URL") == null ? "h2" : "postgresql");
    }

    @Test
    void concurrentConfirmOfSameTokenIngestsOnce() throws Exception {
        Owner o = newOwner();
        long docId = insertFailedDoc(o.kbId(), "confirm-race.txt");
        String token = agentActionService.proposeRetry(
                new ToolContext(o.userId(), o.convId(), o.kbId(), null, null), docId, null).actionToken();
        int n = 4;
        ExecutorService pool = Executors.newFixedThreadPool(n);
        CyclicBarrier barrier = new CyclicBarrier(n);
        List<Future<ActionResultOut>> futures = new ArrayList<>();
        try {
            for (int i = 0; i < n; i++) {
                futures.add(pool.submit(() -> {
                    barrier.await(5, TimeUnit.SECONDS);
                    return agentActionService.confirm(o.userId(), token);
                }));
            }
            int fresh = 0;
            int replayed = 0;
            for (Future<ActionResultOut> f : futures) {
                ActionResultOut r = f.get(20, TimeUnit.SECONDS);
                assertThat(r.status()).isEqualTo("executed");
                if (r.replayed()) {
                    replayed++;
                } else {
                    fresh++;
                }
            }
            assertThat(fresh).isEqualTo(1);
            assertThat(replayed).isEqualTo(n - 1);
        } finally {
            pool.shutdownNow();
        }
        assertThat(ingests(docId)).isEqualTo(1);
        assertThat(auditCount(docId, "document.retry_ingest")).isEqualTo(1);
    }

    @Test
    void confirmAndRestMutuallyExcludeInBothDirections() throws Exception {
        Owner o = newOwner();

        // 方向 1：confirm 先胜出 -> executed，REST 必须拿到 409，只触发 1 次摄入
        long doc1 = insertFailedDoc(o.kbId(), "confirm-first.txt");
        String tok1 = agentActionService.proposeRetry(
                new ToolContext(o.userId(), o.convId(), o.kbId(), null, null), doc1, null).actionToken();
        ActionResultOut confirmFirst = agentActionService.confirm(o.userId(), tok1);
        assertThat(confirmFirst.status()).isEqualTo("executed");
        assertThat(confirmFirst.replayed()).isFalse();
        org.assertj.core.api.Assertions.assertThatThrownBy(() -> documentService.retryIngest(doc1, o.userId()))
                .isInstanceOf(ApiException.class)
                .satisfies(ex -> assertThat(((ApiException) ex).getStatus().value()).isEqualTo(409));
        assertThat(ingests(doc1)).isEqualTo(1);
        assertThat(auditCount(doc1, "document.retry_ingest")).isEqualTo(1);

        // 方向 2：REST 先胜出 -> pending，confirm 必须记为 rejected，只触发 1 次摄入
        long doc2 = insertFailedDoc(o.kbId(), "rest-first.txt");
        String tok2 = agentActionService.proposeRetry(
                new ToolContext(o.userId(), o.convId(), o.kbId(), null, null), doc2, null).actionToken();
        documentService.retryIngest(doc2, o.userId());
        ActionResultOut confirmSecond = agentActionService.confirm(o.userId(), tok2);
        assertThat(confirmSecond.status()).isEqualTo("rejected");
        assertThat(ingests(doc2)).isEqualTo(1);
        assertThat(auditCount(doc2, "document.retry_ingest")).isZero();
    }
}
