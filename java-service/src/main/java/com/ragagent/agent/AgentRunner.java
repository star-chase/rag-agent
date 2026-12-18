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
import java.util.concurrent.CancellationException;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicBoolean;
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
    public static final String OUTPUT_TRUNCATED_ANSWER = "抱歉，回答因长度限制被截断了，请把问题拆小一些或稍后重试。";
    public static final String CONTENT_FILTERED_ANSWER = "抱歉，这次回答未通过内容安全检查，请换个问法。";
    public static final String EMPTY_RESPONSE_ANSWER = "抱歉，模型没有返回有效回答，请稍后重试或换个问法。";
    static final String FINAL_STEP_NOTE = "已到达本次处理的最后一步：不要再调用任何工具，请直接根据上面已有的工具结果回答用户；信息不足就如实说明。";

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
        BooleanSupplier isCancelled = cancelled == null ? () -> false : cancelled;
        long start = System.nanoTime();
        long deadline = start + TimeUnit.SECONDS.toNanos(properties.getRunTimeoutSeconds());
        List<LlmMessage> messages = new ArrayList<>(initialMessages);
        List<LlmToolSpec> specs = toolRegistry.specs();
        int maxSteps = Math.max(2, properties.getMaxSteps());
        RunState st = new RunState(start);

        while (true) {
            if (isCancelled.getAsBoolean()) {
                return st.result("cancelled", null, true, "client_disconnected");
            }
            if (st.steps >= maxSteps) {
                // 只有 maxSteps 极小（模型在最后一步仍坚持调工具）时才会走到这里
                return st.result("max_steps", MAX_STEPS_ANSWER, true, "max_steps_exceeded");
            }
            long remaining = deadline - System.nanoTime();
            if (remaining <= 0) {
                return st.result("timeout", TIMEOUT_ANSWER, true, "run_timeout");
            }
            st.steps++;
            l.onStep(st.steps);
            boolean finalStep = st.steps >= maxSteps;
            List<LlmMessage> callMessages = messages;
            if (finalStep && st.steps > 1) {
                // 最后一步：用 user 角色提示基于已有工具结果直接作答（兼容禁止在首条之后出现 system 角色的 OpenAI 兼容服务端）
                callMessages = new ArrayList<>(messages);
                callMessages.add(LlmMessage.user(FINAL_STEP_NOTE));
            }
            Duration llmTimeout = Duration.ofNanos(Math.min(remaining,
                    TimeUnit.SECONDS.toNanos(properties.getLlmTimeoutSeconds())));
            LlmResponse resp;
            try {
                resp = llmClient.chat(callMessages, specs, llmTimeout, l.streaming() ? l::onDelta : null);
                st.llmCalls++;
            } catch (LlmException ex) {
                st.llmFailures++;
                log.warn("Agent run_id={} step={} LLM failed: {} {}", ctx.runId(), st.steps, ex.getCode(), ex.getMessage());
                boolean timeout = LlmException.TIMEOUT.equals(ex.getCode());
                return st.result(timeout ? "timeout" : "failed", timeout ? TIMEOUT_ANSWER : FAILED_ANSWER, true, ex.getCode());
            } catch (RuntimeException ex) {
                st.llmFailures++;
                log.error("Agent run_id={} step={} unexpected LLM client error", ctx.runId(), st.steps, ex);
                return st.result("failed", FAILED_ANSWER, true, "llm_client_error");
            }
            st.usage = st.usage == null ? resp.usage() : st.usage.plus(resp.usage());

            if (!resp.hasToolCalls()) {
                String answer = resp.content() == null ? "" : resp.content().trim();
                boolean forcedFinalAnswer = finalStep && st.steps > 1;
                String finishReason = resp.finishReason();
                // 模型输出被 max_tokens 截断 / 被内容安全过滤 / 返回空内容：不再静默当作成功回答
                if ("length".equals(finishReason)) {
                    // 已有部分输出时保留给用户看（fallback=false，不补发兜底 delta，避免流式下重复显示）；
                    // 但它是不完整回答，由 AgentService 依据 error_code 决定不落库。没有输出时返回兜底文案。
                    log.warn("Agent run_id={} step={} output truncated by max_tokens (finish_reason=length)", ctx.runId(), st.steps);
                    return answer.isEmpty()
                            ? st.result("failed", OUTPUT_TRUNCATED_ANSWER, true, "output_truncated")
                            : st.result("failed", answer, false, "output_truncated");
                }
                if ("content_filter".equals(finishReason)) {
                    // 被过滤的内容不可信，一律不回传、不落库
                    log.warn("Agent run_id={} step={} output blocked by content filter", ctx.runId(), st.steps);
                    return st.result("failed", CONTENT_FILTERED_ANSWER, true, "content_filtered");
                }
                if (answer.isEmpty()) {
                    if (forcedFinalAnswer) {
                        return st.result("max_steps", MAX_STEPS_ANSWER, true, "max_steps_reached");
                    }
                    log.warn("Agent run_id={} step={} empty model answer (finish_reason={})", ctx.runId(), st.steps, finishReason);
                    return st.result("failed", EMPTY_RESPONSE_ANSWER, true, "empty_response");
                }
                if (forcedFinalAnswer) {
                    return st.result("max_steps", answer, false, "max_steps_reached");
                }
                return st.result("succeeded", answer, false, null);
            }
            if (finalStep) {
                log.warn("Agent run_id={} still requested tools at final step {}", ctx.runId(), st.steps);
                return st.result("max_steps", MAX_STEPS_ANSWER, true, "max_steps_exceeded");
            }

            List<LlmToolCall> calls = normalizeIds(resp.toolCalls());
            messages.add(LlmMessage.assistantToolCalls(resp.content(), calls));
            boolean runTimedOutInStep = false;
            for (LlmToolCall call : calls) {
                // 一步里可能有多个工具调用：每个执行前都检查取消与总超时
                if (isCancelled.getAsBoolean()) {
                    return st.result("cancelled", null, true, "client_disconnected");
                }
                String preview = ToolArgs.truncate(call.arguments(), ARG_PREVIEW_CHARS);
                long t0 = System.nanoTime();
                long toolRemaining = deadline - t0;
                if (toolRemaining <= 0) {
                    // 总超时后不再发伪 tool_call 事件，直接记录未执行工具为 run_timeout
                    runTimedOutInStep = true;
                    st.records.add(new ToolCallRecord(st.steps, call.name(), preview, false, "run_timeout", 0L));
                    l.onToolResult(st.steps, call.name(), false, "run_timeout", 0L);
                    continue;
                }
                l.onToolCall(st.steps, call.name(), preview);
                ToolOutcome outcome;
                if (st.toolCallCount >= properties.getMaxToolCalls()) {
                    outcome = ToolOutcome.error("tool_budget_exceeded", "本次运行的工具调用次数已达上限，请直接根据已有信息回答");
                } else {
                    st.toolCallCount++;
                    long toolTimeout = Math.min(toolRemaining, TimeUnit.SECONDS.toNanos(properties.getToolTimeoutSeconds()));
                    outcome = executeTool(call, ctx, toolTimeout);
                }
                long latency = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - t0);
                st.records.add(new ToolCallRecord(st.steps, call.name(), preview, outcome.ok(), outcome.errorCode(), latency));
                l.onToolResult(st.steps, call.name(), outcome.ok(), outcome.errorCode(), latency);
                messages.add(LlmMessage.tool(call.id(), outcome.content()));
            }
            if (runTimedOutInStep) {
                return st.result("timeout", TIMEOUT_ANSWER, true, "run_timeout");
            }
        }
    }

    /**
     * 校验并执行单个工具调用；永远不抛异常，所有失败都变成可回给模型的错误 JSON。
     *
     * <p>读工具在虚拟线程里执行并按 timeoutNanos 限时；写工具（只做"提议"的短事务）在当前线程同步执行，
     * 由事务超时兜底——这样不会出现"模型收到 tool_timeout、后台却仍提交了待确认操作、前端弹出确认卡片"的不一致。
     */
    ToolOutcome executeTool(LlmToolCall call, ToolContext ctx, long timeoutNanos) {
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
        if (tool.isWrite()) {
            try {
                return ToolOutcome.ok(serialize(tool.execute(ctx, args)));
            } catch (RuntimeException ex) {
                return mapToolException(ctx, tool, ex);
            }
        }
        Map<String, String> mdc = MDC.getCopyOfContextMap();
        final JsonNode finalArgs = args;
        final int sourcesBefore = ctx.sourceCount();
        final AtomicBoolean active = new AtomicBoolean(true);
        final ToolContext guardedCtx = ctx.guarded(active::get);
        Future<Object> future = toolExecutor.submit(() -> {
            if (mdc != null) {
                MDC.setContextMap(mdc);
            }
            try {
                return tool.execute(guardedCtx, finalArgs);
            } finally {
                MDC.clear();
            }
        });
        try {
            Object data = future.get(Math.max(0L, timeoutNanos), TimeUnit.NANOSECONDS);
            return ToolOutcome.ok(serialize(data));
        } catch (TimeoutException ex) {
            synchronized (ctx) {
                active.set(false);
                ctx.rollbackSourcesTo(sourcesBefore);
            }
            future.cancel(true);
            log.warn("Agent run_id={} tool={} timed out", ctx.runId(), tool.name());
            return ToolOutcome.error("tool_timeout", "工具执行超时");
        } catch (InterruptedException ex) {
            synchronized (ctx) {
                active.set(false);
                ctx.rollbackSourcesTo(sourcesBefore);
            }
            future.cancel(true);
            Thread.currentThread().interrupt();
            return ToolOutcome.error("tool_interrupted", "工具执行被中断");
        } catch (ExecutionException ex) {
            synchronized (ctx) {
                active.set(false);
                ctx.rollbackSourcesTo(sourcesBefore);
            }
            if (ex.getCause() instanceof CancellationException) {
                return ToolOutcome.error("tool_timeout", "工具执行超时");
            }
            return mapToolException(ctx, tool, ex.getCause());
        }
    }

    private ToolOutcome mapToolException(ToolContext ctx, AgentTool tool, Throwable cause) {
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

    /** 一次运行的可变统计；llmCalls 只计成功返回的 LLM 调用，失败另计 llmFailures。 */
    private static final class RunState {
        final long start;
        final List<ToolCallRecord> records = new ArrayList<>();
        LlmUsage usage;
        int steps;
        int llmCalls;
        int llmFailures;
        int toolCallCount;

        RunState(long start) {
            this.start = start;
        }

        AgentRunResult result(String status, String answer, boolean fallback, String errorCode) {
            long latency = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - start);
            return new AgentRunResult(status, answer, fallback, steps, llmCalls, llmFailures, List.copyOf(records),
                    usage, latency, errorCode);
        }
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
