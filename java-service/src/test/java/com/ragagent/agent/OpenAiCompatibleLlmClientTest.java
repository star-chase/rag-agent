package com.ragagent.agent;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.ragagent.agent.llm.LlmException;
import com.ragagent.agent.llm.LlmMessage;
import com.ragagent.agent.llm.LlmResponse;
import com.ragagent.agent.llm.LlmToolCall;
import com.ragagent.agent.llm.LlmToolSpec;
import com.ragagent.agent.llm.OpenAiCompatibleLlmClient;
import com.ragagent.agent.tool.ToolArgs;
import com.ragagent.config.AgentProperties;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import okhttp3.mockwebserver.MockResponse;
import okhttp3.mockwebserver.MockWebServer;
import okhttp3.mockwebserver.RecordedRequest;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

/** 手写 OpenAI 兼容客户端的协议测试：请求体格式、tool_calls 解析、流式增量拼接、usage、错误脱敏。 */
class OpenAiCompatibleLlmClientTest {

    private MockWebServer server;
    private OpenAiCompatibleLlmClient client;

    @BeforeEach
    void setUp() throws Exception {
        server = new MockWebServer();
        server.start();
        AgentProperties props = new AgentProperties();
        props.setBaseUrl(server.url("/v1").toString());
        props.setApiKey("sk-unit-test-key");
        props.setModel("deepseek-chat");
        client = new OpenAiCompatibleLlmClient(props);
    }

    @AfterEach
    void tearDown() throws Exception {
        server.shutdown();
    }

    private static List<LlmToolSpec> tools() {
        var s = ToolArgs.schema();
        ToolArgs.prop(s, "query", "string", "q");
        return List.of(new LlmToolSpec("search_knowledge_base", "search", s));
    }

    @Test
    void nonStreamingParsesToolCallsAndUsage() throws Exception {
        server.enqueue(new MockResponse().setHeader("Content-Type", "application/json").setBody("""
                {"choices":[{"index":0,"finish_reason":"tool_calls","message":{"role":"assistant","content":"",
                 "tool_calls":[{"id":"call_1","type":"function","function":{"name":"search_knowledge_base","arguments":"{\\"query\\":\\"年假\\"}"}}]}}],
                 "usage":{"prompt_tokens":120,"completion_tokens":18,"total_tokens":138}}
                """));
        List<LlmMessage> msgs = List.of(LlmMessage.system("s"), LlmMessage.user("年假几天"),
                LlmMessage.assistantToolCalls(null, List.of(new LlmToolCall("old", "x", "{}"))),
                LlmMessage.tool("old", "{\"ok\":true}"));

        LlmResponse r = client.chat(msgs, tools(), Duration.ofSeconds(5), null);

        assertThat(r.toolCalls()).containsExactly(new LlmToolCall("call_1", "search_knowledge_base", "{\"query\":\"年假\"}"));
        assertThat(r.usage().totalTokens()).isEqualTo(138);
        RecordedRequest req = server.takeRequest();
        assertThat(req.getPath()).isEqualTo("/v1/chat/completions");
        assertThat(req.getHeader("Authorization")).isEqualTo("Bearer sk-unit-test-key");
        String body = req.getBody().readUtf8();
        assertThat(body).contains("\"model\":\"deepseek-chat\"").contains("\"stream\":false")
                .contains("\"tool_call_id\":\"old\"").contains("\"type\":\"function\"")
                .contains("\"name\":\"search_knowledge_base\"").contains("\"additionalProperties\":false");
    }

    @Test
    void streamingAccumulatesDeltasToolCallsAndUsage() {
        String sse = """
                data: {"choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}

                data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_9","type":"function","function":{"name":"list_my_","arguments":""}}]}}]}

                data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"knowledge_bases","arguments":"{\\"status\\":"}}]}}]}

                data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"failed\\"}"}}]},"finish_reason":"tool_calls"}]}

                data: {"choices":[],"usage":{"prompt_tokens":50,"completion_tokens":9,"total_tokens":59}}

                data: [DONE]

                """;
        server.enqueue(new MockResponse().setHeader("Content-Type", "text/event-stream").setBody(sse));
        List<String> deltas = new ArrayList<>();

        LlmResponse r = client.chat(List.of(LlmMessage.user("q")), tools(), Duration.ofSeconds(5), deltas::add);

        assertThat(r.toolCalls()).containsExactly(new LlmToolCall("call_9", "list_my_knowledge_bases", "{\"status\":\"failed\"}"));
        assertThat(r.finishReason()).isEqualTo("tool_calls");
        assertThat(r.usage().totalTokens()).isEqualTo(59);
        assertThat(deltas).isEmpty();
        assertThat(r.content()).isNull();
    }

    @Test
    void streamingTextDeltas() throws Exception {
        String sse = """
                data: {"choices":[{"index":0,"delta":{"content":"年假"}}]}

                data: {"choices":[{"index":0,"delta":{"content":"5 天"},"finish_reason":"stop"}]}

                data: [DONE]

                """;
        server.enqueue(new MockResponse().setHeader("Content-Type", "text/event-stream").setBody(sse));
        List<String> deltas = new ArrayList<>();
        LlmResponse r = client.chat(List.of(LlmMessage.user("q")), List.of(), Duration.ofSeconds(5), deltas::add);
        assertThat(deltas).containsExactly("年假", "5 天");
        assertThat(r.content()).isEqualTo("年假5 天");
        assertThat(r.usage()).isNull();
        String body = server.takeRequest().getBody().readUtf8();
        assertThat(body).contains("\"stream\":true").contains("include_usage").doesNotContain("\"tools\"");
    }

    @Test
    void httpErrorDoesNotExposeBodyOrKey() {
        server.enqueue(new MockResponse().setResponseCode(401).setBody("{\"error\":{\"message\":\"invalid key sk-unit-test-key\"}}"));
        assertThatThrownBy(() -> client.chat(List.of(LlmMessage.user("q")), List.of(), Duration.ofSeconds(5), null))
                .isInstanceOf(LlmException.class)
                .hasMessage("LLM 服务返回 HTTP 401")
                .extracting(e -> ((LlmException) e).getCode()).isEqualTo(LlmException.HTTP_ERROR);
    }

    @Test
    void timeoutIsMapped() {
        server.enqueue(new MockResponse().setBody("{}").setHeadersDelay(3, java.util.concurrent.TimeUnit.SECONDS));
        assertThatThrownBy(() -> client.chat(List.of(LlmMessage.user("q")), List.of(), Duration.ofMillis(300), null))
                .isInstanceOf(LlmException.class)
                .extracting(e -> ((LlmException) e).getCode()).isEqualTo(LlmException.TIMEOUT);
    }
}
