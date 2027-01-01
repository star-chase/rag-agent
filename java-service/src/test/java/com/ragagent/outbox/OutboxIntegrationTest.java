package com.ragagent.outbox;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyList;
import static org.mockito.Mockito.when;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.multipart;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.ragagent.agent.AgentActionService;
import com.ragagent.agent.llm.LlmClient;
import com.ragagent.agent.tool.ToolContext;
import com.ragagent.config.RagProperties;
import com.ragagent.dto.AgentDtos.ActionResultOut;
import com.ragagent.entity.AgentPendingActionEntity;
import com.ragagent.entity.AuditLogEntity;
import com.ragagent.entity.DocumentEntity;
import com.ragagent.entity.OutboxEventEntity;
import com.ragagent.mapper.AgentPendingActionMapper;
import com.ragagent.mapper.AuditLogMapper;
import com.ragagent.mapper.DocumentMapper;
import com.ragagent.mapper.OutboxEventMapper;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.time.OffsetDateTime;
import java.time.ZoneOffset;
import java.util.ArrayList;
import java.util.List;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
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
import org.springframework.mock.web.MockMultipartFile;
import org.springframework.test.context.ActiveProfiles;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;
import org.springframework.test.context.bean.override.mockito.MockitoBean;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.MvcResult;

/**
 * P1-1 Transactional Outbox 最终一致性测试：
 * 1) 崩溃后遗留 pending 事件由 OutboxRelayService 扫描补发并透传 event_key + X-Request-Id；
 * 2) 下游瞬时 503 触发指数退避重试，下游恢复后自动变为 sent（文档保持 pending 不误回滚）；
 * 3) 耗尽 max_attempts 进入 DLQ (dead) 时原子补偿 doc=failed + action=failed + 审计日志；
 * 4) 僵尸锁（长时间停留在 processing）超时自动回收并成功投递；
 * 5) 多线程并发 pollOnce 时同一事件仅投递一次。
 */
@SpringBootTest
@AutoConfigureMockMvc
@ActiveProfiles("test")
class OutboxIntegrationTest {

    private static MockWebServer mockAiServer;
    private static final ConcurrentHashMap<Long, AtomicInteger> FAIL_TIMES = new ConcurrentHashMap<>();
    private static final ConcurrentHashMap<Long, AtomicInteger> CALL_COUNT = new ConcurrentHashMap<>();
    private static final ConcurrentHashMap<Long, String> LAST_EVENT_KEY = new ConcurrentHashMap<>();
    private static final ConcurrentHashMap<Long, String> LAST_REQUEST_ID = new ConcurrentHashMap<>();

    @Autowired private MockMvc mockMvc;
    @Autowired private ObjectMapper objectMapper;
    @Autowired private DocumentMapper documentMapper;
    @Autowired private OutboxEventMapper outboxEventMapper;
    @Autowired private AgentPendingActionMapper pendingActionMapper;
    @Autowired private AuditLogMapper auditLogMapper;
    @Autowired private OutboxService outboxService;
    @Autowired private OutboxRelayService outboxRelayService;
    @Autowired private AgentActionService agentActionService;
    @Autowired private RagProperties ragProperties;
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
                String path = request.getPath() == null ? "" : request.getPath();
                if (path.startsWith("/internal/v1/ingest/documents/")) {
                    long docId = Long.parseLong(path.substring("/internal/v1/ingest/documents/".length()));
                    CALL_COUNT.computeIfAbsent(docId, k -> new AtomicInteger()).incrementAndGet();
                    String reqId = request.getHeader("X-Request-Id");
                    if (reqId != null) {
                        LAST_REQUEST_ID.put(docId, reqId);
                    }
                    String body = request.getBody().readUtf8();
                    int idx = body.indexOf("\"event_key\"");
                    if (idx >= 0) {
                        LAST_EVENT_KEY.put(docId, body);
                    }
                    AtomicInteger remainingFails = FAIL_TIMES.get(docId);
                    if (remainingFails != null && remainingFails.getAndDecrement() > 0) {
                        return new MockResponse().setResponseCode(503).setBody("{\"detail\":\"python unavailable\"}");
                    }
                    return new MockResponse()
                            .setResponseCode(202)
                            .setHeader("Content-Type", "application/json")
                            .setBody("{\"document_id\":" + docId + ",\"mode\":\"async\",\"status\":\"queued\",\"task_id\":\"t-outbox\",\"chunk_count\":0}");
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
    void setUp() {
        when(redisTemplate.opsForValue()).thenReturn(valueOperations);
        when(valueOperations.get(any())).thenReturn(null);
        when(redisTemplate.execute(any(RedisScript.class), anyList(), any(), any(), any(), any())).thenReturn(1L);
        when(redisTemplate.execute(any(RedisCallback.class))).thenReturn("PONG");
        when(llmClient.modelName()).thenReturn("mock-llm");
        FAIL_TIMES.clear();
        CALL_COUNT.clear();
        LAST_EVENT_KEY.clear();
        LAST_REQUEST_ID.clear();
    }

    private record Owner(long userId, long kbId, long convId, String token) {
    }

    private Owner newOwner() throws Exception {
        String email = "outbox-" + UUID.randomUUID().toString().substring(0, 8) + "@example.com";
        mockMvc.perform(post("/api/v1/auth/register")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"email\":\"" + email + "\",\"password\":\"password123\",\"name\":\"Outbox\"}"))
                .andExpect(status().isCreated());
        MvcResult login = mockMvc.perform(post("/api/v1/auth/login")
                        .contentType(MediaType.APPLICATION_FORM_URLENCODED)
                        .param("username", email)
                        .param("password", "password123"))
                .andExpect(status().isOk())
                .andReturn();
        String token = "Bearer " + objectMapper.readTree(login.getResponse().getContentAsString()).get("access_token").asText();
        MvcResult kb = mockMvc.perform(post("/api/v1/knowledge-bases")
                        .header(HttpHeaders.AUTHORIZATION, token)
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"name\":\"Outbox测试库\"}"))
                .andExpect(status().isCreated())
                .andReturn();
        long kbId = objectMapper.readTree(kb.getResponse().getContentAsString()).get("id").asLong();
        MvcResult conv = mockMvc.perform(post("/api/v1/conversations")
                        .header(HttpHeaders.AUTHORIZATION, token)
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"knowledge_base_id\":" + kbId + "}"))
                .andExpect(status().isCreated())
                .andReturn();
        long convId = objectMapper.readTree(conv.getResponse().getContentAsString()).get("id").asLong();
        Long userId = jdbcTemplate.queryForObject("SELECT id FROM users WHERE email = ?", Long.class, email);
        return new Owner(userId, kbId, convId, token);
    }

    private long insertDoc(long kbId, String filename, String status) {
        DocumentEntity d = new DocumentEntity();
        d.setKnowledgeBaseId(kbId);
        d.setFilename(filename);
        d.setStorageKey("kb_" + kbId + "/" + filename);
        d.setFileType("txt");
        d.setFileSize(12);
        d.setStatus(status);
        d.setChunkCount(0);
        documentMapper.insert(d);
        return d.getId();
    }

    @Test
    void transient503RetriesViaOutboxRelayAndRecoversWithoutMarkingDocFailed() throws Exception {
        Owner o = newOwner();
        int oldAttempts = ragProperties.getOutbox().getMaxAttempts();
        long oldBase = ragProperties.getOutbox().getBaseBackoffSeconds();
        ragProperties.getOutbox().setMaxAttempts(3);
        ragProperties.getOutbox().setBaseBackoffSeconds(1);
        try {
            // 首次上传后立即派发时先模拟一次 503（通过预先预测/拦截：用自定义 doc + confirm 路径精确控制 docId）
            long docId = insertDoc(o.kbId(), "transient.txt", DocumentEntity.STATUS_FAILED);
            FAIL_TIMES.put(docId, new AtomicInteger(1));

            String actionToken = agentActionService.proposeRetry(
                    new ToolContext(o.userId(), o.convId(), o.kbId(), null, null), docId, "transient test"
            ).actionToken();

            // 首次派发失败但未耗尽 max_attempts(3)：文档仍保持 pending，outbox 进入 pending 等待退避重试
            ActionResultOut res = agentActionService.confirm(o.userId(), actionToken);
            assertThat(res.status()).isEqualTo(AgentPendingActionEntity.STATUS_EXECUTED);
            assertThat(documentMapper.selectById(docId).getStatus()).isEqualTo(DocumentEntity.STATUS_PENDING);

            OutboxEventEntity ev = outboxEventMapper.selectOne(new LambdaQueryWrapper<OutboxEventEntity>()
                    .eq(OutboxEventEntity::getAggregateId, docId));
            assertThat(ev).isNotNull();
            assertThat(ev.getStatus()).isEqualTo(OutboxEventEntity.STATUS_PENDING);
            assertThat(ev.getAttempts()).isEqualTo(1);
            assertThat(ev.getEventKey()).isEqualTo("ingest:action:" + actionToken);

            // 将 next_retry_at 拨回过去模拟退避到期，Relay 扫描后第 2 次派发成功 -> sent
            ev.setNextRetryAt(OffsetDateTime.now(ZoneOffset.UTC).minusSeconds(1));
            outboxEventMapper.updateById(ev);
            assertThat(outboxRelayService.pollOnce()).isGreaterThanOrEqualTo(1);

            OutboxEventEntity after = outboxEventMapper.selectById(ev.getId());
            assertThat(after.getStatus()).isEqualTo(OutboxEventEntity.STATUS_SENT);
            assertThat(after.getAttempts()).isEqualTo(2);
            assertThat(CALL_COUNT.get(docId).get()).isEqualTo(2);
            assertThat(LAST_EVENT_KEY.get(docId)).contains("ingest:action:" + actionToken);
        } finally {
            ragProperties.getOutbox().setMaxAttempts(oldAttempts);
            ragProperties.getOutbox().setBaseBackoffSeconds(oldBase);
        }
    }

    @Test
    void exhaustedRetriesMoveToDeadLetterAndAtomicallyCompensateDocActionAndAudit() throws Exception {
        Owner o = newOwner();
        int oldAttempts = ragProperties.getOutbox().getMaxAttempts();
        ragProperties.getOutbox().setMaxAttempts(2);
        try {
            long docId = insertDoc(o.kbId(), "dlq-doc.txt", DocumentEntity.STATUS_FAILED);
            FAIL_TIMES.put(docId, new AtomicInteger(10));

            String actionToken = agentActionService.proposeRetry(
                    new ToolContext(o.userId(), o.convId(), o.kbId(), null, null), docId, "dlq test"
            ).actionToken();

            // Attempt 1 失败 -> 仍在重试队列
            agentActionService.confirm(o.userId(), actionToken);
            OutboxEventEntity ev = outboxEventMapper.selectOne(new LambdaQueryWrapper<OutboxEventEntity>()
                    .eq(OutboxEventEntity::getAggregateId, docId));
            assertThat(ev.getStatus()).isEqualTo(OutboxEventEntity.STATUS_PENDING);

            // Attempt 2 失败 -> 达到 maxAttempts=2 -> 进入 DLQ 并原子补偿
            ev.setNextRetryAt(OffsetDateTime.now(ZoneOffset.UTC).minusSeconds(1));
            outboxEventMapper.updateById(ev);
            outboxRelayService.pollOnce();

            OutboxEventEntity dead = outboxEventMapper.selectById(ev.getId());
            assertThat(dead.getStatus()).isEqualTo(OutboxEventEntity.STATUS_DEAD);
            assertThat(dead.getAttempts()).isEqualTo(2);
            assertThat(documentMapper.selectById(docId).getStatus()).isEqualTo(DocumentEntity.STATUS_FAILED);

            AgentPendingActionEntity action = pendingActionMapper.selectOne(
                    new LambdaQueryWrapper<AgentPendingActionEntity>()
                            .eq(AgentPendingActionEntity::getActionToken, actionToken));
            assertThat(action.getStatus()).isEqualTo(AgentPendingActionEntity.STATUS_FAILED);

            long failAudits = auditLogMapper.selectCount(new LambdaQueryWrapper<AuditLogEntity>()
                    .eq(AuditLogEntity::getResourceId, docId)
                    .eq(AuditLogEntity::getAction, "document.retry_ingest_dispatch_failed"));
            assertThat(failAudits).isEqualTo(1);
        } finally {
            ragProperties.getOutbox().setMaxAttempts(oldAttempts);
        }
    }

    @Test
    void crashStrandedEventAndStaleLockAreRecoveredAndConcurrentPollersDeliverOnce() throws Exception {
        Owner o = newOwner();
        // 1) 模拟提交后崩溃遗留的 pending 事件（从未执行 dispatchNow）
        long doc1 = insertDoc(o.kbId(), "stranded.txt", DocumentEntity.STATUS_PENDING);
        OutboxEventEntity stranded = outboxService.enqueueDocumentIngest(
                doc1, o.userId(), null, "upload", "ingest:crash:" + doc1);
        stranded.setRequestId("req-crash-recover-1");
        outboxEventMapper.updateById(stranded);

        // 2) 模拟抢占后 SIGKILL 卡死在 processing 的僵尸锁事件
        long doc2 = insertDoc(o.kbId(), "stale-lock.txt", DocumentEntity.STATUS_PENDING);
        OutboxEventEntity stale = outboxService.enqueueDocumentIngest(
                doc2, o.userId(), null, "upload", "ingest:stale:" + doc2);
        stale.setStatus(OutboxEventEntity.STATUS_PROCESSING);
        stale.setLockedAt(OffsetDateTime.now(ZoneOffset.UTC).minusMinutes(5));
        outboxEventMapper.updateById(stale);

        assertThat(outboxRelayService.recoverStaleLocks()).isGreaterThanOrEqualTo(1);

        // 3) 4 个并发 poller 竞争派发：每条事件只能被派发恰好 1 次
        int threads = 4;
        ExecutorService pool = Executors.newFixedThreadPool(threads);
        CyclicBarrier barrier = new CyclicBarrier(threads);
        List<Future<Integer>> futures = new ArrayList<>();
        try {
            for (int i = 0; i < threads; i++) {
                futures.add(pool.submit(() -> {
                    barrier.await(5, TimeUnit.SECONDS);
                    return outboxRelayService.pollOnce();
                }));
            }
            for (Future<Integer> f : futures) {
                f.get(15, TimeUnit.SECONDS);
            }
        } finally {
            pool.shutdownNow();
        }

        assertThat(outboxEventMapper.selectById(stranded.getId()).getStatus()).isEqualTo(OutboxEventEntity.STATUS_SENT);
        assertThat(outboxEventMapper.selectById(stale.getId()).getStatus()).isEqualTo(OutboxEventEntity.STATUS_SENT);
        assertThat(CALL_COUNT.get(doc1).get()).isEqualTo(1);
        assertThat(CALL_COUNT.get(doc2).get()).isEqualTo(1);
        assertThat(LAST_REQUEST_ID.get(doc1)).isEqualTo("req-crash-recover-1");
    }

    @Test
    void uploadWritesOutboxEventAtomicallyAndDispatchesImmediately() throws Exception {
        Owner o = newOwner();
        MockMultipartFile file = new MockMultipartFile(
                "file", "outbox-upload.md", "text/markdown", "# Outbox\n测试内容。".getBytes(StandardCharsets.UTF_8));

        MvcResult res = mockMvc.perform(multipart("/api/v1/knowledge-bases/" + o.kbId() + "/documents")
                        .file(file)
                        .header(HttpHeaders.AUTHORIZATION, o.token())
                        .header("X-Request-Id", "req-upload-outbox"))
                .andExpect(status().isCreated())
                .andExpect(jsonPath("$.status").value("pending"))
                .andReturn();
        long docId = objectMapper.readTree(res.getResponse().getContentAsString()).get("id").asLong();

        OutboxEventEntity ev = outboxEventMapper.selectOne(new LambdaQueryWrapper<OutboxEventEntity>()
                .eq(OutboxEventEntity::getAggregateId, docId));
        assertThat(ev).isNotNull();
        assertThat(ev.getStatus()).isEqualTo(OutboxEventEntity.STATUS_SENT);
        assertThat(ev.getRequestId()).isEqualTo("req-upload-outbox");
        assertThat(CALL_COUNT.get(docId).get()).isEqualTo(1);
    }
}
