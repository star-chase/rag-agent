package com.ragagent.controller;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyList;
import static org.mockito.Mockito.when;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.asyncDispatch;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.delete;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.multipart;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.patch;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.header;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.request;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.ragagent.config.RagProperties;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import okhttp3.mockwebserver.MockResponse;
import okhttp3.mockwebserver.MockWebServer;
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
import org.springframework.mock.web.MockMultipartFile;
import org.springframework.test.context.ActiveProfiles;
import org.springframework.test.context.DynamicPropertyRegistry;
import org.springframework.test.context.DynamicPropertySource;
import org.springframework.test.context.bean.override.mockito.MockitoBean;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.test.web.servlet.MvcResult;

@SpringBootTest
@AutoConfigureMockMvc
@ActiveProfiles("test")
class RagApiIntegrationTest {

    private static MockWebServer mockAiServer;

    @Autowired
    private MockMvc mockMvc;

    @Autowired
    private ObjectMapper objectMapper;

    @Autowired
    private RagProperties ragProperties;

    @MockitoBean
    private StringRedisTemplate redisTemplate;

    @MockitoBean
    private ValueOperations<String, String> valueOperations;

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
    static void registerAiUrl(DynamicPropertyRegistry registry) {
        registry.add("rag.ai.base-url", () -> mockAiServer.url("/").toString());
    }

    @BeforeEach
    @SuppressWarnings("unchecked")
    void stubRedis() {
        when(redisTemplate.opsForValue()).thenReturn(valueOperations);
        when(valueOperations.get(any())).thenReturn(null);
        when(redisTemplate.execute(any(RedisScript.class), anyList(), any(), any(), any(), any())).thenReturn(1L);
        when(redisTemplate.execute(any(RedisCallback.class))).thenReturn("PONG");
    }

    private String registerAndLogin(String email, String name) throws Exception {
        mockMvc.perform(post("/api/v1/auth/register")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("""
                                {"email":"%s","password":"password123","name":"%s"}
                                """.formatted(email, name)))
                .andExpect(status().isCreated())
                .andExpect(jsonPath("$.email").value(email));

        MvcResult loginRes = mockMvc.perform(post("/api/v1/auth/login")
                        .contentType(MediaType.APPLICATION_FORM_URLENCODED)
                        .param("username", email)
                        .param("password", "password123"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.token_type").value("bearer"))
                .andExpect(jsonPath("$.user.email").value(email))
                .andReturn();

        JsonNode json = objectMapper.readTree(loginRes.getResponse().getContentAsString());
        return "Bearer " + json.get("access_token").asText();
    }

    @Test
    void fullMultiTenantLifecycleAndRagFlow() throws Exception {
        // 未登录访问受保护端点应返回 401
        mockMvc.perform(get("/api/v1/knowledge-bases"))
                .andExpect(status().isUnauthorized())
                .andExpect(jsonPath("$.detail").exists());

        String tokenA = registerAndLogin("alice@example.com", "Alice");
        String tokenB = registerAndLogin("bob@example.com", "Bob");

        // 重复邮箱注册返回 409
        mockMvc.perform(post("/api/v1/auth/register")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("""
                                {"email":"alice@example.com","password":"password123","name":"Dup"}
                                """))
                .andExpect(status().isConflict())
                .andExpect(jsonPath("$.detail").value("邮箱已被注册"));

        // Alice 创建知识库并更新名称
        MvcResult kbRes = mockMvc.perform(post("/api/v1/knowledge-bases")
                        .header(HttpHeaders.AUTHORIZATION, tokenA)
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("""
                                {"name":"员工手册","description":"制度库"}
                                """))
                .andExpect(status().isCreated())
                .andExpect(jsonPath("$.name").value("员工手册"))
                .andReturn();
        long kbId = objectMapper.readTree(kbRes.getResponse().getContentAsString()).get("id").asLong();

        mockMvc.perform(patch("/api/v1/knowledge-bases/" + kbId)
                        .header(HttpHeaders.AUTHORIZATION, tokenA)
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("""
                                {"name":"员工制度手册"}
                                """))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.name").value("员工制度手册"));

        // Bob 越权访问 Alice 的知识库 -> 统一返回 404
        mockMvc.perform(get("/api/v1/knowledge-bases/" + kbId)
                        .header(HttpHeaders.AUTHORIZATION, tokenB))
                .andExpect(status().isNotFound());

        // 非法文件类型拦截 400
        MockMultipartFile badFile = new MockMultipartFile(
                "file", "malware.exe", "application/octet-stream", "abc".getBytes(StandardCharsets.UTF_8)
        );
        mockMvc.perform(multipart("/api/v1/knowledge-bases/" + kbId + "/documents")
                        .file(badFile)
                        .header(HttpHeaders.AUTHORIZATION, tokenA))
                .andExpect(status().isBadRequest());

        // 上传合法 Markdown 文档 -> 触发 Python /internal/v1/ingest/documents/{id}
        mockAiServer.enqueue(new MockResponse()
                .setHeader("Content-Type", "application/json")
                .setBody("""
                        {"document_id": 1, "mode": "async", "status": "queued", "task_id": "t-1", "chunk_count": 0}
                        """));
        MockMultipartFile mdFile = new MockMultipartFile(
                "file", "policy.md", "text/markdown", "# 考勤\n弹性打卡九点到十点。".getBytes(StandardCharsets.UTF_8)
        );
        MvcResult docRes = mockMvc.perform(multipart("/api/v1/knowledge-bases/" + kbId + "/documents")
                        .file(mdFile)
                        .header(HttpHeaders.AUTHORIZATION, tokenA))
                .andExpect(status().isCreated())
                .andExpect(jsonPath("$.filename").value("policy.md"))
                .andExpect(jsonPath("$.status").value("pending"))
                .andReturn();
        long docId = objectMapper.readTree(docRes.getResponse().getContentAsString()).get("id").asLong();

        // Bob 越权查 Alice 文档 -> 404
        mockMvc.perform(get("/api/v1/documents/" + docId)
                        .header(HttpHeaders.AUTHORIZATION, tokenB))
                .andExpect(status().isNotFound());

        // 知识库统计包含 document_count = 1
        mockMvc.perform(get("/api/v1/knowledge-bases")
                        .header(HttpHeaders.AUTHORIZATION, tokenA))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$[0].document_count").value(1));

        // Alice 创建会话
        MvcResult convRes = mockMvc.perform(post("/api/v1/conversations")
                        .header(HttpHeaders.AUTHORIZATION, tokenA)
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("""
                                {"knowledge_base_id": %d, "title": "考勤咨询"}
                                """.formatted(kbId)))
                .andExpect(status().isCreated())
                .andReturn();
        long convId = objectMapper.readTree(convRes.getResponse().getContentAsString()).get("id").asLong();

        // 非流式问答 -> 调用 Python /internal/v1/rag/ask 并持久化消息
        mockAiServer.enqueue(new MockResponse()
                .setHeader("Content-Type", "application/json")
                .setBody("""
                        {
                          "answer": "弹性打卡时间为九点到十点 [1]。",
                          "sources": [{"chunk_id": 101, "document_id": %d, "filename": "policy.md", "snippet": "弹性打卡九点到十点", "score": 0.91}],
                          "refused": false,
                          "rewrite_applied": false
                        }
                        """.formatted(docId)));

        mockMvc.perform(post("/api/v1/conversations/" + convId + "/ask")
                        .header(HttpHeaders.AUTHORIZATION, tokenA)
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("""
                                {"question": "几点上班？"}
                                """))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.cached").value(false))
                .andExpect(jsonPath("$.answer").value("弹性打卡时间为九点到十点 [1]。"))
                .andExpect(jsonPath("$.sources[0].filename").value("policy.md"));

        // 流式问答 -> 调用 Python /internal/v1/rag/ask-stream，验证 SSE 帧与段 2 落库
        String streamPayload = """
                data: {"type":"sources","sources":[{"chunk_id":101,"document_id":1,"filename":"policy.md","snippet":"弹性打卡","score":0.91}]}

                data: {"type":"delta","text":"九点到"}

                data: {"type":"delta","text":"十点 [1]"}

                data: {"type":"done","refused":false}

                """;
        mockAiServer.enqueue(new MockResponse()
                .setHeader("Content-Type", "text/event-stream; charset=utf-8")
                .setBody(streamPayload));

        MvcResult asyncResult = mockMvc.perform(post("/api/v1/conversations/" + convId + "/ask-stream")
                        .header(HttpHeaders.AUTHORIZATION, tokenA)
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("""
                                {"question": "上班打卡时间是多少？"}
                                """))
                .andExpect(request().asyncStarted())
                .andReturn();

        MvcResult sseDone = mockMvc.perform(asyncDispatch(asyncResult))
                .andExpect(status().isOk())
                .andReturn();
        String sseText = sseDone.getResponse().getContentAsString(StandardCharsets.UTF_8);
        assertThat(sseText).contains("\"type\":\"sources\"");
        assertThat(sseText).contains("九点到");
        assertThat(sseText).contains("十点 [1]");
        assertThat(sseText).contains("\"type\":\"done\"");
        assertThat(sseText).contains("\"message_id\"");

        // 历史消息应落库 4 条（2 轮 user + assistant）
        mockMvc.perform(get("/api/v1/conversations/" + convId + "/messages")
                        .header(HttpHeaders.AUTHORIZATION, tokenA))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.length()").value(4))
                .andExpect(jsonPath("$[3].role").value("assistant"))
                .andExpect(jsonPath("$[3].content").value("九点到十点 [1]"));

        // 聚合健康检查
        mockAiServer.enqueue(new MockResponse()
                .setHeader("Content-Type", "application/json")
                .setBody("""
                        {"status":"ok","checks":{"db":"ok","redis":"ok"},"ai_config":{"llm_mode":"fake","embedding_mode":"fake"}}
                        """));
        mockMvc.perform(get("/api/v1/health"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.status").value("ok"))
                .andExpect(jsonPath("$.checks.db").value("ok"))
                .andExpect(jsonPath("$.checks.redis").value("ok"))
                .andExpect(jsonPath("$.checks.ai_service").value("ok"))
                .andExpect(jsonPath("$.service").value("java-business-layer"));

        // 删除文档与知识库
        mockMvc.perform(delete("/api/v1/documents/" + docId)
                        .header(HttpHeaders.AUTHORIZATION, tokenA))
                .andExpect(status().isNoContent());
        mockMvc.perform(delete("/api/v1/knowledge-bases/" + kbId)
                        .header(HttpHeaders.AUTHORIZATION, tokenA))
                .andExpect(status().isNoContent());
    }

    @Test
    void uploadIngestDispatchFailureReturns202FailedAndSupportsRetryAndMcpProxy() throws Exception {
        String tokenA = registerAndLogin("retry-alice@example.com", "RetryAlice");
        String tokenB = registerAndLogin("retry-bob@example.com", "RetryBob");

        MvcResult kbRes = mockMvc.perform(post("/api/v1/knowledge-bases")
                        .header(HttpHeaders.AUTHORIZATION, tokenA)
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("""
                                {"name":"重试测试库","description":"N10"}
                                """))
                .andExpect(status().isCreated())
                .andReturn();
        long kbId = objectMapper.readTree(kbRes.getResponse().getContentAsString()).get("id").asLong();

        // N10 + P1-1 Outbox DLQ：耗尽最大派发次数（maxAttempts=1）进入死信队列并原子补偿为 failed（返回 202），防止用户重传产生重复文档
        int oldMaxAttempts = ragProperties.getOutbox().getMaxAttempts();
        ragProperties.getOutbox().setMaxAttempts(1);
        MvcResult uploadRes;
        try {
            mockAiServer.enqueue(new MockResponse()
                    .setResponseCode(500)
                    .setHeader("Content-Type", "application/json")
                    .setBody("{\"detail\":\"broker temporarily down\"}"));

            MockMultipartFile mdFile = new MockMultipartFile(
                    "file", "retry-doc.md", "text/markdown", "# 重试测试\n内容。".getBytes(StandardCharsets.UTF_8)
            );
            uploadRes = mockMvc.perform(multipart("/api/v1/knowledge-bases/" + kbId + "/documents")
                            .file(mdFile)
                            .header(HttpHeaders.AUTHORIZATION, tokenA))
                    .andExpect(status().isAccepted())
                    .andExpect(jsonPath("$.status").value("failed"))
                    .andExpect(jsonPath("$.error_message").isNotEmpty())
                    .andReturn();
        } finally {
            ragProperties.getOutbox().setMaxAttempts(oldMaxAttempts);
        }
        long docId = objectMapper.readTree(uploadRes.getResponse().getContentAsString()).get("id").asLong();

        // 跨租户重试返回 404
        mockMvc.perform(post("/api/v1/documents/" + docId + "/retry")
                        .header(HttpHeaders.AUTHORIZATION, tokenB))
                .andExpect(status().isNotFound());

        // 原用户重试成功：重新触发摄入并回到 pending（202）
        mockAiServer.enqueue(new MockResponse()
                .setHeader("Content-Type", "application/json")
                .setBody("""
                        {"document_id": %d, "mode": "async", "status": "queued", "task_id": "t-retry", "chunk_count": 0}
                        """.formatted(docId)));
        mockMvc.perform(post("/api/v1/documents/" + docId + "/retry")
                        .header(HttpHeaders.AUTHORIZATION, tokenA))
                .andExpect(status().isAccepted())
                .andExpect(jsonPath("$.status").value("pending"))
                .andExpect(jsonPath("$.error_message").doesNotExist());

        // 非 failed 状态下重复重试返回 409
        mockMvc.perform(post("/api/v1/documents/" + docId + "/retry")
                        .header(HttpHeaders.AUTHORIZATION, tokenA))
                .andExpect(status().isConflict());

        // S9: MCP Proxy 透传 200 JSON-RPC 与 401 WWW-Authenticate
        mockAiServer.enqueue(new MockResponse()
                .setResponseCode(200)
                .setHeader("Content-Type", "application/json")
                .setHeader("MCP-Protocol-Version", "2025-03-26")
                .setBody("{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"tools\":[]}}"));
        mockMvc.perform(post("/mcp")
                        .header(HttpHeaders.AUTHORIZATION, tokenA)
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/list\"}"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.result.tools").isArray());

        mockAiServer.enqueue(new MockResponse()
                .setResponseCode(401)
                .setHeader("Content-Type", "application/json")
                .setHeader(HttpHeaders.WWW_AUTHENTICATE, "Bearer error=\"invalid_token\"")
                .setBody("{\"detail\":\"无效或过期的令牌\"}"));
        mockMvc.perform(post("/mcp")
                        .header(HttpHeaders.AUTHORIZATION, "Bearer invalid")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\"}"))
                .andExpect(status().isUnauthorized())
                .andExpect(header().string(HttpHeaders.WWW_AUTHENTICATE, "Bearer error=\"invalid_token\""));
    }
}
