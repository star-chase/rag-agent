package com.ragagent.agent;

import static org.assertj.core.api.Assertions.assertThat;

import com.ragagent.agent.llm.LlmCallOptions;
import com.ragagent.agent.llm.LlmMessage;
import com.ragagent.agent.llm.LlmResponse;
import com.ragagent.agent.llm.LlmToolSpec;
import com.ragagent.agent.llm.ResilientRoutingLlmClient;
import com.ragagent.agent.tool.ToolArgs;
import com.ragagent.config.AgentProperties;
import io.micrometer.core.instrument.simple.SimpleMeterRegistry;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;

/**
 * 可选真实多模型 API 联调测试（仅在显式设置 RUN_LIVE_LLM_TEST=true 时执行，不影响离线 mvn test）。
 * 直接验证 Java ResilientRoutingLlmClient 对火山方舟 Agent Plan 三档模型（Primary / Fallback / Fast）的
 * 非流式、function calling、SSE 流式与主通道故障自动 Failover。
 */
@EnabledIfEnvironmentVariable(named = "RUN_LIVE_LLM_TEST", matches = "true")
class LiveMultiModelRoutingTest {

    private static Map<String, String> loadEnv() throws IOException {
        Map<String, String> merged = new LinkedHashMap<>();
        Path dotenv = Path.of("../.env");
        if (!Files.exists(dotenv)) {
            dotenv = Path.of(".env");
        }
        if (Files.exists(dotenv)) {
            for (String line : Files.readAllLines(dotenv)) {
                String trimmed = line.trim();
                if (trimmed.isEmpty() || trimmed.startsWith("#")) {
                    continue;
                }
                int eq = trimmed.indexOf('=');
                if (eq > 0) {
                    merged.put(trimmed.substring(0, eq).trim(), trimmed.substring(eq + 1).trim());
                }
            }
        }
        merged.putAll(System.getenv());
        return merged;
    }

    private static AgentProperties buildProperties(Map<String, String> env, String primaryBaseOverride) {
        String key = env.getOrDefault("AGENT_LLM_API_KEY", env.getOrDefault("ARK_PLAN_API_KEY", ""));
        String baseUrl = env.getOrDefault("AGENT_LLM_BASE_URL", "https://ark.cn-beijing.volces.com/api/plan/v3");

        AgentProperties props = new AgentProperties();
        props.setBaseUrl(primaryBaseOverride != null ? primaryBaseOverride : baseUrl);
        props.setApiKey(key);
        props.setModel(env.getOrDefault("AGENT_LLM_MODEL", "kimi-k3.1-pro"));
        props.setTemperature(Double.parseDouble(env.getOrDefault("AGENT_LLM_TEMPERATURE", "1.0")));

        props.getFallback().setEnabled(true);
        props.getFallback().setBaseUrl(env.getOrDefault("AGENT_FALLBACK_LLM_BASE_URL", baseUrl));
        props.getFallback().setApiKey(env.getOrDefault("AGENT_FALLBACK_LLM_API_KEY", key));
        props.getFallback().setModel(env.getOrDefault("AGENT_FALLBACK_LLM_MODEL", "doubao-seed-2.1-lite"));
        props.getFallback().setTemperature(
                Double.parseDouble(env.getOrDefault("AGENT_FALLBACK_LLM_TEMPERATURE", "0.2")));

        props.getFast().setEnabled(true);
        props.getFast().setBaseUrl(env.getOrDefault("AGENT_FAST_LLM_BASE_URL", baseUrl));
        props.getFast().setApiKey(env.getOrDefault("AGENT_FAST_LLM_API_KEY", key));
        props.getFast().setModel(env.getOrDefault("AGENT_FAST_LLM_MODEL", "deepseek-v4-flash"));
        props.getFast().setTemperature(
                Double.parseDouble(env.getOrDefault("AGENT_FAST_LLM_TEMPERATURE", "0.2")));

        props.getResilience().setMaxRetriesPerTarget(0);
        return props;
    }

    @Test
    void verifiesLivePrimaryFastStreamFunctionCallingAndFailover() throws Exception {
        Map<String, String> env = loadEnv();
        SimpleMeterRegistry metrics = new SimpleMeterRegistry();
        AgentProperties props = buildProperties(env, null);
        ResilientRoutingLlmClient client = new ResilientRoutingLlmClient(props, metrics);

        // 1) Primary 非流式 + Function Calling
        var schema = ToolArgs.schema();
        ToolArgs.prop(schema, "query", "string", "检索词");
        ToolArgs.required(schema, "query");
        List<LlmToolSpec> tools = List.of(new LlmToolSpec("search_knowledge_base", "检索企业知识库", schema));

        LlmResponse toolResp = client.chat(
                List.of(LlmMessage.user("请调用 search_knowledge_base 查询差旅报销标准")),
                tools,
                Duration.ofSeconds(45),
                null
        );
        assertThat(toolResp.hasToolCalls()).isTrue();
        assertThat(toolResp.toolCalls().get(0).name()).isEqualTo("search_knowledge_base");
        assertThat(toolResp.targetName()).isEqualTo("primary");
        assertThat(toolResp.fallbackUsed()).isFalse();
        assertThat(toolResp.usage()).isNotNull();
        System.out.printf("JAVA_LIVE_TOOL ok model=%s target=%s calls=%s tokens=%s%n",
                toolResp.modelUsed(), toolResp.targetName(), toolResp.toolCalls().get(0).arguments(),
                toolResp.usage().totalTokens());

        // 2) Fast 档位路由
        LlmResponse fastResp = client.chat(
                List.of(LlmMessage.user("用15字以内说明什么是Outbox模式")),
                List.of(),
                Duration.ofSeconds(30),
                null,
                LlmCallOptions.fast()
        );
        assertThat(fastResp.content()).isNotBlank();
        assertThat(fastResp.targetName()).isEqualTo("fast");
        assertThat(fastResp.fallbackUsed()).isFalse();
        assertThat(fastResp.usage()).isNotNull();
        System.out.printf("JAVA_LIVE_FAST ok model=%s target=%s tokens=%s text=%s%n",
                fastResp.modelUsed(), fastResp.targetName(), fastResp.usage().totalTokens(),
                fastResp.content().trim());

        // 3) Primary SSE 流式 + Usage
        List<String> deltas = new ArrayList<>();
        long t0 = System.nanoTime();
        long[] ttftMs = {-1L};
        LlmResponse streamResp = client.chat(
                List.of(LlmMessage.user("用20字以内解释什么是熔断器")),
                List.of(),
                Duration.ofSeconds(45),
                piece -> {
                    if (ttftMs[0] < 0) {
                        ttftMs[0] = (System.nanoTime() - t0) / 1_000_000L;
                    }
                    deltas.add(piece);
                }
        );
        assertThat(deltas).isNotEmpty();
        assertThat(streamResp.content()).isNotBlank();
        assertThat(streamResp.usage()).isNotNull();
        System.out.printf("JAVA_LIVE_STREAM ok model=%s chunks=%d ttft_ms=%d tokens=%s text=%s%n",
                streamResp.modelUsed(), deltas.size(), ttftMs[0], streamResp.usage().totalTokens(),
                streamResp.content().trim());

        // 4) 主通道不可达 -> 自动 Failover 至真实 Fallback 模型 (doubao-seed-2.1-lite)
        AgentProperties failoverProps = buildProperties(env, "http://127.0.0.1:9/v1");
        ResilientRoutingLlmClient failoverClient = new ResilientRoutingLlmClient(failoverProps, metrics);
        LlmResponse fbResp = failoverClient.chat(
                List.of(LlmMessage.user("用15字以内回答：主备切换的作用是什么？")),
                List.of(),
                Duration.ofSeconds(60),
                null
        );
        assertThat(fbResp.content()).isNotBlank();
        assertThat(fbResp.fallbackUsed()).isTrue();
        assertThat(fbResp.targetName()).isEqualTo("fallback");
        assertThat(fbResp.modelUsed()).isEqualTo(failoverProps.getFallback().getModel());
        assertThat(fbResp.usage()).isNotNull();
        System.out.printf("JAVA_LIVE_FAILOVER ok model=%s target=%s fallback_used=%s attempts=%d tokens=%s text=%s%n",
                fbResp.modelUsed(), fbResp.targetName(), fbResp.fallbackUsed(), fbResp.attempts(),
                fbResp.usage().totalTokens(), fbResp.content().trim());
    }
}
