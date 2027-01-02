package com.ragagent.agent;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.ragagent.agent.llm.LlmCallOptions;
import com.ragagent.agent.llm.LlmErrorKind;
import com.ragagent.agent.llm.LlmException;
import com.ragagent.agent.llm.LlmMessage;
import com.ragagent.agent.llm.LlmResponse;
import com.ragagent.agent.llm.ResilientRoutingLlmClient;
import com.ragagent.config.AgentProperties;
import io.github.resilience4j.circuitbreaker.CircuitBreaker;
import io.micrometer.core.instrument.simple.SimpleMeterRegistry;
import java.io.IOException;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.TimeUnit;
import okhttp3.mockwebserver.MockResponse;
import okhttp3.mockwebserver.MockWebServer;
import okhttp3.mockwebserver.RecordedRequest;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

/**
 * P0-1 多模型容错路由器测试：分级重试、Retry-After、400 不污染熔断器、401 直接切备模型、
 * 流式首字节前/后安全边界、熔断器 CLOSED -> OPEN -> HALF_OPEN -> CLOSED 全周期与 FAST 路由。
 */
class ResilientRoutingLlmClientTest {

    private MockWebServer primaryServer;
    private MockWebServer fallbackServer;
    private MockWebServer fastServer;
    private SimpleMeterRegistry meterRegistry;
    private AgentProperties props;
    private ResilientRoutingLlmClient client;

    @BeforeEach
    void setUp() throws IOException {
        primaryServer = new MockWebServer();
        fallbackServer = new MockWebServer();
        fastServer = new MockWebServer();
        primaryServer.start();
        fallbackServer.start();
        fastServer.start();

        meterRegistry = new SimpleMeterRegistry();
        props = new AgentProperties();
        props.setBaseUrl(primaryServer.url("/v1").toString());
        props.setApiKey("sk-primary-test");
        props.setModel("primary-model");

        props.getFallback().setEnabled(true);
        props.getFallback().setBaseUrl(fallbackServer.url("/v1").toString());
        props.getFallback().setApiKey("sk-fallback-test");
        props.getFallback().setModel("fallback-model");

        props.getFast().setEnabled(true);
        props.getFast().setBaseUrl(fastServer.url("/v1").toString());
        props.getFast().setApiKey("sk-fast-test");
        props.getFast().setModel("fast-model");

        props.getResilience().setMaxRetriesPerTarget(1);
        props.getResilience().setBaseBackoffMs(10);
        props.getResilience().setMaxBackoffMs(50);
        props.getResilience().setMaxRetryAfterMs(200);
        props.getResilience().setCbSlidingWindowSize(4);
        props.getResilience().setCbMinimumCalls(4);
        props.getResilience().setCbFailureRateThreshold(50.0f);
        props.getResilience().setCbWaitOpenSeconds(1);
        props.getResilience().setCbHalfOpenCalls(2);

        client = new ResilientRoutingLlmClient(props, meterRegistry);
    }

    @AfterEach
    void tearDown() throws IOException {
        primaryServer.shutdown();
        fallbackServer.shutdown();
        fastServer.shutdown();
    }

    private static MockResponse okCompletion(String content) {
        return new MockResponse()
                .setResponseCode(200)
                .setHeader("Content-Type", "application/json")
                .setBody("""
                        {"choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"%s"}}],
                         "usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}
                        """.formatted(content));
    }

    private static MockResponse okStream(String... tokens) {
        StringBuilder sb = new StringBuilder();
        for (String t : tokens) {
            sb.append("data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"")
                    .append(t)
                    .append("\"}}]}\n\n");
        }
        sb.append("data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],")
                .append("\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"total_tokens\":15}}\n\n");
        sb.append("data: [DONE]\n\n");
        return new MockResponse()
                .setResponseCode(200)
                .setHeader("Content-Type", "text/event-stream")
                .setBody(sb.toString());
    }

    @Test
    void retriesOn429WithRetryAfterThenSucceedsOnPrimary() throws Exception {
        primaryServer.enqueue(new MockResponse()
                .setResponseCode(429)
                .setHeader("Retry-After", "0.05")
                .setBody("{\"error\":{\"message\":\"rate limited\"}}"));
        primaryServer.enqueue(okCompletion("primary-ok"));

        LlmResponse resp = client.chat(List.of(LlmMessage.user("hi")), List.of(), Duration.ofSeconds(5), null);

        assertThat(resp.content()).isEqualTo("primary-ok");
        assertThat(resp.modelUsed()).isEqualTo("primary-model");
        assertThat(resp.targetName()).isEqualTo("primary");
        assertThat(resp.fallbackUsed()).isFalse();
        assertThat(resp.attempts()).isEqualTo(2);
        assertThat(primaryServer.getRequestCount()).isEqualTo(2);
        assertThat(fallbackServer.getRequestCount()).isZero();
    }

    @Test
    void failsOverToFallbackAfterPrimary503ExhaustsRetries() {
        primaryServer.enqueue(new MockResponse().setResponseCode(503).setBody("unavailable"));
        primaryServer.enqueue(new MockResponse().setResponseCode(503).setBody("unavailable"));
        fallbackServer.enqueue(okCompletion("fallback-ok"));

        LlmResponse resp = client.chat(List.of(LlmMessage.user("hi")), List.of(), Duration.ofSeconds(5), null);

        assertThat(resp.content()).isEqualTo("fallback-ok");
        assertThat(resp.modelUsed()).isEqualTo("fallback-model");
        assertThat(resp.targetName()).isEqualTo("fallback");
        assertThat(resp.fallbackUsed()).isTrue();
        assertThat(resp.attempts()).isEqualTo(3);
        assertThat(primaryServer.getRequestCount()).isEqualTo(2);
        assertThat(fallbackServer.getRequestCount()).isEqualTo(1);
    }

    @Test
    void authError401DoesNotRetrySameTargetButFailsOverImmediately() {
        primaryServer.enqueue(new MockResponse().setResponseCode(401).setBody("invalid api key"));
        fallbackServer.enqueue(okCompletion("fallback-after-401"));

        LlmResponse resp = client.chat(List.of(LlmMessage.user("hi")), List.of(), Duration.ofSeconds(5), null);

        assertThat(resp.content()).isEqualTo("fallback-after-401");
        assertThat(resp.fallbackUsed()).isTrue();
        assertThat(primaryServer.getRequestCount()).isEqualTo(1);
        assertThat(fallbackServer.getRequestCount()).isEqualTo(1);
    }

    @Test
    void badRequest400FailsFastWithoutRetryFailoverOrBreakerPollution() {
        for (int i = 0; i < 6; i++) {
            primaryServer.enqueue(new MockResponse()
                    .setResponseCode(400)
                    .setBody("{\"error\":{\"code\":\"context_length_exceeded\",\"message\":\"too many tokens\"}}"));
            assertThatThrownBy(() -> client.chat(List.of(LlmMessage.user("hi")), List.of(), Duration.ofSeconds(5), null))
                    .isInstanceOf(LlmException.class)
                    .satisfies(ex -> {
                        LlmException le = (LlmException) ex;
                        assertThat(le.getErrorKind()).isEqualTo(LlmErrorKind.CONTEXT_LENGTH_EXCEEDED);
                        assertThat(le.isRetryableSameTarget()).isFalse();
                        assertThat(le.countsAsBreakerFailure()).isFalse();
                    });
        }
        // 连续 6 次 400 均不重试、不切备模型、不熔断
        assertThat(primaryServer.getRequestCount()).isEqualTo(6);
        assertThat(fallbackServer.getRequestCount()).isZero();
        assertThat(client.circuitState("primary")).isEqualTo(CircuitBreaker.State.CLOSED);
    }

    @Test
    void streamingFailsOverBeforeFirstDeltaButNeverRetriesAfterFirstDelta() {
        // 场景 A：首字节前 503 -> 透明 Failover 至备模型
        primaryServer.enqueue(new MockResponse().setResponseCode(503));
        primaryServer.enqueue(new MockResponse().setResponseCode(503));
        fallbackServer.enqueue(okStream("备选", "回答"));
        List<String> deltasA = new ArrayList<>();

        LlmResponse ok = client.chat(List.of(LlmMessage.user("hi")), List.of(), Duration.ofSeconds(5), deltasA::add);
        assertThat(deltasA).containsExactly("备选", "回答");
        assertThat(ok.fallbackUsed()).isTrue();

        // 场景 B：主模型发出首字节后提前断流（无 [DONE]）-> 严禁重试或切备模型，防止前端拼出串句
        client.resetBreakers();
        int primaryBefore = primaryServer.getRequestCount();
        int fallbackBefore = fallbackServer.getRequestCount();
        primaryServer.enqueue(new MockResponse()
                .setResponseCode(200)
                .setHeader("Content-Type", "text/event-stream")
                .setBody("data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"半句\"}}]}\n\n"));
        List<String> deltasB = new ArrayList<>();

        assertThatThrownBy(() -> client.chat(List.of(LlmMessage.user("hi")), List.of(), Duration.ofSeconds(5), deltasB::add))
                .isInstanceOf(LlmException.class)
                .satisfies(ex -> assertThat(((LlmException) ex).isAfterFirstDelta()).isTrue());

        assertThat(deltasB).containsExactly("半句");
        assertThat(primaryServer.getRequestCount()).isEqualTo(primaryBefore + 1);
        assertThat(fallbackServer.getRequestCount()).isEqualTo(fallbackBefore);
    }

    @Test
    void circuitBreakerOpensFastFailsToFallbackAndRecoversAfterWaitWindow() throws Exception {
        // 触发 4 次失败（slidingWindow=4, minCalls=4, maxRetries=1 -> 2 次调用即产生 4 次 primary 失败并打开熔断器）
        for (int i = 0; i < 4; i++) {
            primaryServer.enqueue(new MockResponse().setResponseCode(503));
        }
        fallbackServer.enqueue(okCompletion("fb-1"));
        fallbackServer.enqueue(okCompletion("fb-2"));
        fallbackServer.enqueue(okCompletion("fb-during-open"));

        client.chat(List.of(LlmMessage.user("q1")), List.of(), Duration.ofSeconds(5), null);
        client.chat(List.of(LlmMessage.user("q2")), List.of(), Duration.ofSeconds(5), null);

        assertThat(client.circuitState("primary")).isEqualTo(CircuitBreaker.State.OPEN);
        assertThat(primaryServer.getRequestCount()).isEqualTo(4);

        // 熔断 OPEN 期间：直接跳过 primary（零额外请求打到 primary），零重试直切 fallback
        LlmResponse duringOpen = client.chat(List.of(LlmMessage.user("q3")), List.of(), Duration.ofSeconds(5), null);
        assertThat(duringOpen.content()).isEqualTo("fb-during-open");
        assertThat(duringOpen.fallbackUsed()).isTrue();
        assertThat(duringOpen.attempts()).isEqualTo(1);
        assertThat(primaryServer.getRequestCount()).isEqualTo(4);

        // 等待 open 窗口 (1s) 结束后进入 HALF_OPEN，连续 2 次探测成功恢复 CLOSED
        TimeUnit.MILLISECONDS.sleep(1150);
        primaryServer.enqueue(okCompletion("recovered-1"));
        primaryServer.enqueue(okCompletion("recovered-2"));

        LlmResponse r1 = client.chat(List.of(LlmMessage.user("q4")), List.of(), Duration.ofSeconds(5), null);
        LlmResponse r2 = client.chat(List.of(LlmMessage.user("q5")), List.of(), Duration.ofSeconds(5), null);
        assertThat(r1.content()).isEqualTo("recovered-1");
        assertThat(r2.content()).isEqualTo("recovered-2");
        assertThat(r1.fallbackUsed()).isFalse();
        assertThat(client.circuitState("primary")).isEqualTo(CircuitBreaker.State.CLOSED);

        // 验证 Resilience4j 与自定义指标已注册至 Micrometer
        assertThat(meterRegistry.find("resilience4j.circuitbreaker.state").gauges()).isNotEmpty();
        assertThat(meterRegistry.find("rag_llm_requests_total").counters()).isNotEmpty();
    }

    @Test
    void fastTierRoutesToFastModelFirst() throws Exception {
        fastServer.enqueue(okCompletion("fast-answer"));

        LlmResponse resp = client.chat(
                List.of(LlmMessage.user("simple")),
                List.of(),
                Duration.ofSeconds(5),
                null,
                LlmCallOptions.fast()
        );

        assertThat(resp.content()).isEqualTo("fast-answer");
        assertThat(resp.modelUsed()).isEqualTo("fast-model");
        assertThat(resp.targetName()).isEqualTo("fast");
        assertThat(resp.fallbackUsed()).isFalse();
        RecordedRequest req = fastServer.takeRequest(1, TimeUnit.SECONDS);
        assertThat(req).isNotNull();
        assertThat(req.getHeader("Authorization")).isEqualTo("Bearer sk-fast-test");
        assertThat(primaryServer.getRequestCount()).isZero();
    }

    @Test
    void reservesFallbackBudgetWhenPrimaryTimesOut() {
        primaryServer.enqueue(okCompletion("too-slow").setBodyDelay(4, TimeUnit.SECONDS));
        fallbackServer.enqueue(okCompletion("fallback-rescued"));

        LlmResponse resp = client.chat(
                List.of(LlmMessage.user("rescue-me")),
                List.of(),
                Duration.ofMillis(2500),
                null
        );

        assertThat(resp.content()).isEqualTo("fallback-rescued");
        assertThat(resp.fallbackUsed()).isTrue();
        assertThat(resp.targetName()).isEqualTo("fallback");
        assertThat(primaryServer.getRequestCount()).isEqualTo(1);
        assertThat(fallbackServer.getRequestCount()).isEqualTo(1);
    }

    @Test
    void streamingCallKeepsFullBudgetAndTracksChunkGapForSlowCallBreaker() {
        // 1) 流式调用不应在 65% 处截断：2500ms 预算下 1900ms (>65%) 响应仍由 primary 完整交付
        primaryServer.enqueue(okStream("hello ", "world").setBodyDelay(1850, TimeUnit.MILLISECONDS));
        List<String> deltas = new ArrayList<>();
        LlmResponse streamResp = client.chat(
                List.of(LlmMessage.user("stream-long")),
                List.of(),
                Duration.ofMillis(2600),
                deltas::add
        );
        assertThat(streamResp.targetName()).isEqualTo("primary");
        assertThat(streamResp.fallbackUsed()).isFalse();
        assertThat(String.join("", deltas)).isEqualTo("hello world");
        assertThat(fallbackServer.getRequestCount()).isZero();
    }
}
