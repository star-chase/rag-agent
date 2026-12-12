package com.ragagent.agent;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.JsonNode;
import com.ragagent.agent.AgentRunResult.ToolCallRecord;
import com.ragagent.agent.llm.LlmClient;
import com.ragagent.agent.llm.LlmException;
import com.ragagent.agent.llm.LlmMessage;
import com.ragagent.agent.llm.LlmResponse;
import com.ragagent.agent.llm.LlmToolCall;
import com.ragagent.agent.llm.LlmToolSpec;
import com.ragagent.agent.llm.LlmUsage;
import com.ragagent.agent.tool.AgentTool;
import com.ragagent.agent.tool.ToolArgs;
import com.ragagent.agent.tool.ToolArgumentException;
import com.ragagent.agent.tool.ToolContext;
import com.ragagent.agent.tool.ToolRegistry;
import com.ragagent.common.ApiException;
import com.ragagent.config.AgentProperties;
import jakarta.annotation.PreDestroy;
import java.time.Duration;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.function.BooleanSupplier;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.slf4j.MDC;
import org.springframework.stereotype.Component;

/**
 * 手写的 ReAct 风格工具调用循环（OpenAI 兼容 function calling）：
 *
 * <pre>
 * loop:
 *   检查 取消 / 最大步数 / 总超时
 *   LLM(messages, tools) -> 无 tool_calls：最终回答，结束
 *                        -> 有 tool_calls：逐个 校验参数 -> 执行(带超时) -> 结果(JSON) 追加为 tool 消息
 * </pre>
 *
 * 防护：最大步数、最大工具调用数、总超时 + 单次 LLM/工具超时、参数校验、
 * 工具异常统一换成错误码（堆栈只进服务端日志），每步记录耗时与 token。
 */
@Component
public class AgentRunner {

    public static final String MAX_STEPS_ANSWER = "抱歉，这个问题需要的步骤超过了单次处理上限，请把问题拆小一些再试。";
    public static final String TIMEOUT_ANSWER = "抱歉，处理超时了，请稍后重试或换个问法。";
    public static final String FAILED_ANSWER = "抱歉，智能助手暂时不可用，请稍后重试。";

    private static final Logger log = LoggerFactory.getLogger(AgentRunner.class);
    private static final int ARG_PREVIEW_CHARS = 300;

    private final LlmClient llmClient;
    private final ToolRegistry toolRegistry;
    private final AgentProperties properties;
    private final ExecutorService toolExecutor = Executors.newVirtualThreadPerTaskExecutor();

    public AgentRunner(LlmClient llmClient, ToolRegistry toolRegistry, AgentProperties properties) {
        this.llmClient = llmClient;
        this.toolRegistry = toolRegistry;
        this.properties = properties;
    }

    @PreDestroy
    void shutdown() {
        toolExecutor.shutdownNow();
    }

    public AgentRunResult run(List<LlmMessage> initialMessages, ToolContext ctx, AgentListener listener,
                              BooleanSupplier cancelled) {
        AgentListener l = listener == null ? AgentListener.NOOP : listener;
        long start = System.nanoTime();
        long deadline = start + TimeUnit.SECONDS.toNanos(properties.getRunTimeoutSeconds());
        List<LlmMessage> messages = new ArrayList<>(initialMessages);
        List<LlmToolSpec> specs = toolRegistry.specs();
        List<ToolCallRecord> records = new ArrayList<>();
        LlmUsage usage = null;
        int steps = 0;
        int toolCallCount = 0;

        while (true) {
            if (cancelled != null && cancelled.getAsBoolean()) {
                return result("cancelled", null, steps, records, usage, start, "client_disconnected");
            }
            if (steps >= properties.getMaxSteps()) {
                log.warn("Agent run_id={} hit max steps {}", ctx.runId(), properties.getMaxSteps());
                return result("max_steps", MAX_STEPS_ANSWER, steps, records, usage, start, "max_steps_exceeded");
            }
            long remaining = deadline - System.nanoTime();
            if (remaining <= 0) {
                return result("timeout", TIMEOUT_ANSWER, steps, records, usage, start, "run_timeout");
            }
            steps++;
            l.onStep(steps);
            Duration llmTimeout = Duration.ofNanos(Math.min(remaining,
                    TimeUnit.SECONDS.toNanos(properties.getLlmTimeoutSeconds())));
            LlmResponse resp;
            try {
                resp = llmClient.chat(messages, specs, llmTimeout, l.streaming() ? l::onDelta : null);
            } catch (LlmException ex) {
                log.warn("Agent run_id={} step={} LLM failed: {} {}", ctx.runId(), steps, ex.getCode(), ex.getMessage());
                boolean timeout = LlmException.TIMEOUT.equals(ex.getCode());
                return result(timeout ? "timeout" : "failed", timeout ? TIMEOUT_ANSWER : FAILED_ANSWER,
                        steps, records, usage, start, ex.getCode());
            } catch (RuntimeException ex) {
                log.error("Agent run_id={} step={} unexpected LLM client error", ctx.runId(), steps, ex);
                return result("failed", FAILED_ANSWER, steps, records, usage, start, "llm_client_error");
            }
            usage = usage == null ? resp.usage() : usage.plus(resp.usage());

            if (!resp.hasToolCalls()) {
                String answer = resp.content() == null ? "" : resp.content().trim();
                return result("succeeded", answer, steps, records, usage, start, null);
            }

            List<LlmToolCall> calls = normalizeIds(resp.toolCalls());
            messages.add(LlmMessage.assistantToolCalls(resp.content(), calls));
            for (LlmToolCall call : calls) {
                String preview = ToolArgs.truncate(call.arguments(), ARG_PREVIEW_CHARS);
                l.onToolCall(steps, call.name(), preview);
                long t0 = System.nanoTime();
                ToolOutcome outcome;
                if (toolCallCount >= properties.getMaxToolCalls()) {
                    outcome = ToolOutcome.error("tool_budget_exceeded", "本次运行的工具调用次数已达上限，请直接根据已有信息回答");
                } else {
                    toolCallCount++;
                    outcome = executeTool(call, ctx);
                }
                long latency = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - t0);
                records.add(new ToolCallRecord(steps, call.name(), preview, outcome.ok(), outcome.errorCode(), latency));
                l.onToolResult(steps, call.name(), outcome.ok(), outcome.errorCode(), latency);
                messages.add(LlmMessage.tool(call.id(), outcome.content()));
            }
        }
    }

    /** 校验并执行单个工具调用；永远不抛异常，所有失败都变成可回给模型的错误 JSON。 */
    ToolOutcome executeTool(LlmToolCall call, ToolContext ctx) {
        AgentTool tool = toolRegistry.find(call.name()).orElse(null);
        if (tool == null) {
            return ToolOutcome.error("unknown_tool", "不存在名为 " + ToolArgs.truncate(call.name(), 40)
                    + " 的工具，可用工具: " + toolRegistry.names());
        }
        JsonNode args;
        try {
            String raw = call.arguments() == null || call.arguments().isBlank() ? "{}" : call.arguments();
            args = ToolArgs.JSON.readTree(raw);
            if (args == null || !args.isObject()) {
                return ToolOutcome.error("invalid_arguments", "参数必须是 JSON 对象");
            }
        } catch (JsonProcessingException ex) {
            return ToolOutcome.error("invalid_arguments", "参数不是合法 JSON");
        }
        Map<String, String> mdc = MDC.getCopyOfContextMap();
        final JsonNode finalArgs = args;
        Future<Object> future = toolExecutor.submit(() -> {
            if (mdc != null) {
                MDC.setContextMap(mdc);
            }
            try {
                return tool.execute(ctx, finalArgs);
            } finally {
                MDC.clear();
            }
        });
        try {
            Object data = future.get(properties.getToolTimeoutSeconds(), TimeUnit.SECONDS);
            return ToolOutcome.ok(serialize(data));
        } catch (TimeoutException ex) {
            future.cancel(true);
            log.warn("Agent run_id={} tool={} timed out", ctx.runId(), tool.name());
            return ToolOutcome.error("tool_timeout", "工具执行超时");
        } catch (InterruptedException ex) {
            future.cancel(true);
            Thread.currentThread().interrupt();
            return ToolOutcome.error("tool_interrupted", "工具执行被中断");
        } catch (ExecutionException ex) {
            Throwable cause = ex.getCause();
            if (cause instanceof ToolArgumentException tae) {
                return ToolOutcome.error("invalid_arguments", tae.getMessage());
            }
            if (cause instanceof ApiException api) {
                // ApiException.detail 是面向用户的业务文案（如"文档不存在"），可以安全回给模型
                return ToolOutcome.error("business_error", api.getDetail());
            }
            // 未预期异常：完整堆栈只进服务端日志，模型与前端只拿到通用错误码
            log.error("Agent run_id={} tool={} failed", ctx.runId(), tool.name(), cause);
            return ToolOutcome.error("tool_internal_error", "工具执行失败");
        }
    }

    private String serialize(Object data) {
        Map<String, Object> wrapper = new LinkedHashMap<>();
        wrapper.put("ok", true);
        wrapper.put("data", data);
        try {
            String json = ToolArgs.JSON.writeValueAsString(wrapper);
            int max = properties.getMaxToolResultChars();
            if (json.length() <= max) {
                return json;
            }
            String dataJson = ToolArgs.JSON.writeValueAsString(data);
            Map<String, Object> truncated = new LinkedHashMap<>();
            truncated.put("ok", true);
            truncated.put("truncated", true);
            truncated.put("data_preview", dataJson.substring(0, Math.max(0, Math.min(dataJson.length(), max - 100))));
            return ToolArgs.JSON.writeValueAsString(truncated);
        } catch (JsonProcessingException ex) {
            log.error("Failed to serialize tool result", ex);
            return "{\"ok\":false,\"error\":{\"code\":\"tool_internal_error\",\"message\":\"工具结果序列化失败\"}}";
        }
    }

    private static List<LlmToolCall> normalizeIds(List<LlmToolCall> calls) {
        List<LlmToolCall> out = new ArrayList<>(calls.size());
        for (LlmToolCall c : calls) {
            String id = c.id() == null || c.id().isBlank() ? "call_" + UUID.randomUUID().toString().substring(0, 8) : c.id();
            out.add(new LlmToolCall(id, c.name(), c.arguments()));
        }
        return out;
    }

    private AgentRunResult result(String status, String answer, int steps, List<ToolCallRecord> records,
                                  LlmUsage usage, long start, String errorCode) {
        long latency = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - start);
        return new AgentRunResult(status, answer, steps, steps, List.copyOf(records), usage, latency, errorCode);
    }

    record ToolOutcome(boolean ok, String content, String errorCode) {

        static ToolOutcome ok(String content) {
            return new ToolOutcome(true, content, null);
        }

        static ToolOutcome error(String code, String message) {
            Map<String, Object> err = new LinkedHashMap<>();
            err.put("code", code);
            err.put("message", message);
            Map<String, Object> wrapper = new LinkedHashMap<>();
            wrapper.put("ok", false);
            wrapper.put("error", err);
            try {
                return new ToolOutcome(false, ToolArgs.JSON.writeValueAsString(wrapper), code);
            } catch (JsonProcessingException ex) {
                return new ToolOutcome(false, "{\"ok\":false}", code);
            }
        }
    }
}
