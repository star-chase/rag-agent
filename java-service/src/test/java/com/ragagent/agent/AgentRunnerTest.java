package com.ragagent.agent;

import static org.assertj.core.api.Assertions.assertThat;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ObjectNode;
import com.ragagent.agent.llm.LlmClient;
import com.ragagent.agent.llm.LlmException;
import com.ragagent.agent.llm.LlmMessage;
import com.ragagent.agent.llm.LlmResponse;
import com.ragagent.agent.llm.LlmToolCall;
import com.ragagent.agent.llm.LlmToolSpec;
import com.ragagent.agent.llm.LlmUsage;
import com.ragagent.agent.tool.AgentTool;
import com.ragagent.agent.tool.ToolArgs;
import com.ragagent.agent.tool.ToolContext;
import com.ragagent.agent.tool.ToolRegistry;
import com.ragagent.common.ApiException;
import com.ragagent.config.AgentProperties;
import java.time.Duration;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Consumer;
import java.util.function.Function;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

/** AgentRunner 单测：用脚本化的假 LLM 驱动循环，覆盖工具选择、参数校验、异常脱敏、超步数、超时、token 统计。 */
class AgentRunnerTest {

    private AgentProperties props;
    private final AtomicInteger echoCalls = new AtomicInteger();
    private final List<JsonNode> echoArgs = new ArrayList<>();

    /** 测试用工具：必填 text（≤20 字），可选 n（1~3）。 */
    private final AgentTool echoTool = new AgentTool() {
        @Override
        public String name() {
            return "echo";
        }

        @Override
        public String description() {
            return "echo";
        }

        @Override
        public ObjectNode parameters() {
            ObjectNode s = ToolArgs.schema();
            ToolArgs.prop(s, "text", "string", "t");
            ToolArgs.prop(s, "n", "integer", "n");
            ToolArgs.required(s, "text");
            return s;
        }

        @Override
        public Object execute(ToolContext ctx, JsonNode args) {
            ToolArgs.rejectUnknown(args, Set.of("text", "n"));
            String text = ToolArgs.string(args, "text", true, 20);
            Long n = ToolArgs.longValue(args, "n", false, 1, 3);
            echoCalls.incrementAndGet();
            echoArgs.add(args);
            return Map.of("echo", text, "n", n == null ? 1 : n, "user_id", ctx.userId());
        }
    };

    private final AgentTool explodingTool = new AgentTool() {
        @Override
        public String name() {
            return "explode";
        }

        @Override
        public String description() {
            return "always fails";
        }

        @Override
        public ObjectNode parameters() {
            return ToolArgs.schema();
        }

        @Override
        public Object execute(ToolContext ctx, JsonNode args) {
            throw new IllegalStateException("jdbc:postgresql://db/rag password=hunter2 failed");
        }
    };

    private final AgentTool forbiddenTool = new AgentTool() {
        @Override
        public String name() {
            return "forbidden";
        }

        @Override
        public String description() {
            return "business rejection";
        }

        @Override
        public ObjectNode parameters() {
            return ToolArgs.schema();
        }

        @Override
        public Object execute(ToolContext ctx, JsonNode args) {
            throw ApiException.notFound("文档不存在");
        }
    };

    private final AgentTool slowTool = new AgentTool() {
        @Override
        public String name() {
            return "slow";
        }

        @Override
        public String description() {
            return "sleeps";
        }

        @Override
        public ObjectNode parameters() {
            return ToolArgs.schema();
        }

        @Override
        public Object execute(ToolContext ctx, JsonNode args) {
            try {
                Thread.sleep(5_000);
            } catch (InterruptedException ex) {
                Thread.currentThread().interrupt();
            }
            return Map.of();
        }
    };

    @BeforeEach
    void setUp() {
        props = new AgentProperties();
        props.setApiKey("unit-test");
        props.setMaxSteps(4);
        props.setMaxToolCalls(5);
        props.setRunTimeoutSeconds(30);
        props.setLlmTimeoutSeconds(10);
        props.setToolTimeoutSeconds(1);
    }

    /** 按顺序返回预设响应的假 LLM，并记录每次收到的消息。 */
    static final class ScriptedLlm implements LlmClient {
        final Deque<Function<List<LlmMessage>, LlmResponse>> script = new ArrayDeque<>();
        final List<List<LlmMessage>> received = new ArrayList<>();
        final List<Boolean> streamFlags = new ArrayList<>();

        ScriptedLlm then(LlmResponse resp) {
            script.add(m -> resp);
            return this;
        }

        ScriptedLlm thenThrow(LlmException ex) {
            script.add(m -> {
                throw ex;
            });
            return this;
        }

        @Override
        public LlmResponse chat(List<LlmMessage> messages, List<LlmToolSpec> tools, Duration timeout, Consumer<String> onDelta) {
            received.add(List.copyOf(messages));
            streamFlags.add(onDelta != null);
            Function<List<LlmMessage>, LlmResponse> next = script.isEmpty()
                    ? m -> new LlmResponse("(script exhausted)", List.of(), "stop", null)
                    : script.poll();
            LlmResponse resp = next.apply(messages);
            if (onDelta != null && resp.content() != null && !resp.hasToolCalls()) {
                onDelta.accept(resp.content());
            }
            return resp;
        }

        @Override
        public String modelName() {
            return "scripted";
        }
    }

    private static LlmResponse call(String id, String name, String args, LlmUsage usage) {
        return new LlmResponse(null, List.of(new LlmToolCall(id, name, args)), "tool_calls", usage);
    }

    private static LlmResponse answer(String text, LlmUsage usage) {
        return new LlmResponse(text, List.of(), "stop", usage);
    }

    private AgentRunner runner(LlmClient llm) {
        return new AgentRunner(llm, new ToolRegistry(List.of(echoTool, explodingTool, forbiddenTool, slowTool)), props);
    }

    private static ToolContext ctx() {
        return new ToolContext(7L, 11L, 13L, 99L, null);
    }

    private static List<LlmMessage> initial() {
        return List.of(LlmMessage.system("sys"), LlmMessage.user("hi"));
    }

    @Test
    void selectsToolThenAnswersAndSumsUsage() {
        ScriptedLlm llm = new ScriptedLlm()
                .then(call("c1", "echo", "{\"text\":\"hello\",\"n\":2}", new LlmUsage(10, 5, 15)))
                .then(answer("done", new LlmUsage(20, 7, 27)));

        AgentRunResult r = runner(llm).run(initial(), ctx(), AgentListener.NOOP, () -> false);

        assertThat(r.status()).isEqualTo("succeeded");
        assertThat(r.answer()).isEqualTo("done");
        assertThat(r.steps()).isEqualTo(2);
        assertThat(r.llmCalls()).isEqualTo(2);
        assertThat(r.toolCalls()).hasSize(1);
        assertThat(r.toolCalls().get(0).name()).isEqualTo("echo");
        assertThat(r.toolCalls().get(0).ok()).isTrue();
        assertThat(r.usage()).isEqualTo(new LlmUsage(30, 12, 42));
        assertThat(echoCalls.get()).isEqualTo(1);

        // 第二次 LLM 调用应看到 assistant(tool_calls) + tool(result, tool_call_id=c1)，且结果带服务端注入的 user_id
        List<LlmMessage> second = llm.received.get(1);
        LlmMessage toolMsg = second.get(second.size() - 1);
        assertThat(toolMsg.role()).isEqualTo("tool");
        assertThat(toolMsg.toolCallId()).isEqualTo("c1");
        assertThat(toolMsg.content()).contains("\"ok\":true").contains("\"echo\":\"hello\"").contains("\"user_id\":7");
        assertThat(second.get(second.size() - 2).toolCalls()).hasSize(1);
    }

    @Test
    void invalidArgumentsAreReturnedToModelWithoutExecutingTool() {
        ScriptedLlm llm = new ScriptedLlm()
                .then(call("c1", "echo", "{\"n\":2}", null))                       // 缺必填 text
                .then(call("c2", "echo", "{\"text\":\"a\",\"n\":9}", null))       // n 越界
                .then(call("c3", "echo", "{\"text\":\"a\",\"evil\":1}", null))    // 未知字段
                .then(call("c4", "echo", "not json", null))                           // 非法 JSON
                .then(answer("sorry", null));
        props.setMaxSteps(6);

        AgentRunResult r = runner(llm).run(initial(), ctx(), AgentListener.NOOP, () -> false);

        assertThat(r.status()).isEqualTo("succeeded");
        assertThat(echoCalls.get()).isZero();
        assertThat(r.toolCalls()).extracting(AgentRunResult.ToolCallRecord::errorCode)
                .containsExactly("invalid_arguments", "invalid_arguments", "invalid_arguments", "invalid_arguments");
        String lastToolMsg = llm.received.get(1).get(llm.received.get(1).size() - 1).content();
        assertThat(lastToolMsg).contains("缺少必填参数: text");
        assertThat(llm.received.get(2).get(llm.received.get(2).size() - 1).content()).contains("1~3");
        assertThat(llm.received.get(3).get(llm.received.get(3).size() - 1).content()).contains("未知参数");
        assertThat(r.usage()).isNull();
    }

    @Test
    void numericStringArgumentIsAcceptedStrictly() {
        ScriptedLlm llm = new ScriptedLlm()
                .then(call("c1", "echo", "{\"text\":\"a\",\"n\":\"3\"}", null))
                .then(answer("ok", null));
        AgentRunResult r = runner(llm).run(initial(), ctx(), AgentListener.NOOP, () -> false);
        assertThat(r.toolCalls().get(0).ok()).isTrue();
        assertThat(echoCalls.get()).isEqualTo(1);
    }

    @Test
    void unknownToolAndExceptionsDoNotLeakInternals() {
        ScriptedLlm llm = new ScriptedLlm()
                .then(call("c1", "drop_database", "{}", null))
                .then(call("c2", "explode", "{}", null))
                .then(call("c3", "forbidden", "{}", null))
                .then(answer("ok", null));
        props.setMaxSteps(6);

        AgentRunResult r = runner(llm).run(initial(), ctx(), AgentListener.NOOP, () -> false);

        assertThat(r.toolCalls()).extracting(AgentRunResult.ToolCallRecord::errorCode)
                .containsExactly("unknown_tool", "tool_internal_error", "business_error");
        String explodeMsg = llm.received.get(2).get(llm.received.get(2).size() - 1).content();
        assertThat(explodeMsg).contains("工具执行失败")
                .doesNotContain("hunter2").doesNotContain("jdbc").doesNotContain("IllegalStateException")
                .doesNotContain("at com.");
        String forbiddenMsg = llm.received.get(3).get(llm.received.get(3).size() - 1).content();
        assertThat(forbiddenMsg).contains("文档不存在");
    }

    @Test
    void stopsAtMaxSteps() {
        props.setMaxSteps(3);
        props.setMaxToolCalls(100);
        ScriptedLlm llm = new ScriptedLlm();
        for (int i = 0; i < 10; i++) {
            llm.then(call("c" + i, "echo", "{\"text\":\"loop\"}", new LlmUsage(1, 1, 2)));
        }

        AgentRunResult r = runner(llm).run(initial(), ctx(), AgentListener.NOOP, () -> false);

        assertThat(r.status()).isEqualTo("max_steps");
        assertThat(r.errorCode()).isEqualTo("max_steps_exceeded");
        assertThat(r.steps()).isEqualTo(3);
        assertThat(llm.received).hasSize(3);
        assertThat(r.answer()).isEqualTo(AgentRunner.MAX_STEPS_ANSWER);
        assertThat(r.usage()).isEqualTo(new LlmUsage(3, 3, 6));
    }

    @Test
    void toolBudgetLimitsParallelCalls() {
        props.setMaxToolCalls(2);
        LlmResponse parallel = new LlmResponse(null, List.of(
                new LlmToolCall("a", "echo", "{\"text\":\"1\"}"),
                new LlmToolCall("b", "echo", "{\"text\":\"2\"}"),
                new LlmToolCall("c", "echo", "{\"text\":\"3\"}")), "tool_calls", null);
        ScriptedLlm llm = new ScriptedLlm().then(parallel).then(answer("ok", null));

        AgentRunResult r = runner(llm).run(initial(), ctx(), AgentListener.NOOP, () -> false);

        assertThat(echoCalls.get()).isEqualTo(2);
        assertThat(r.toolCalls()).extracting(AgentRunResult.ToolCallRecord::errorCode)
                .containsExactly(null, null, "tool_budget_exceeded");
    }

    @Test
    void toolTimeoutIsReported() {
        ScriptedLlm llm = new ScriptedLlm().then(call("c1", "slow", "{}", null)).then(answer("ok", null));
        long t0 = System.nanoTime();
        AgentRunResult r = runner(llm).run(initial(), ctx(), AgentListener.NOOP, () -> false);
        assertThat(r.toolCalls().get(0).errorCode()).isEqualTo("tool_timeout");
        assertThat(Duration.ofNanos(System.nanoTime() - t0)).isLessThan(Duration.ofSeconds(4));
    }

    @Test
    void llmTimeoutAndFailureMapToStatus() {
        AgentRunResult timeout = runner(new ScriptedLlm().thenThrow(new LlmException(LlmException.TIMEOUT, "t")))
                .run(initial(), ctx(), AgentListener.NOOP, () -> false);
        assertThat(timeout.status()).isEqualTo("timeout");
        assertThat(timeout.errorCode()).isEqualTo(LlmException.TIMEOUT);
        assertThat(timeout.answer()).isEqualTo(AgentRunner.TIMEOUT_ANSWER);

        AgentRunResult failed = runner(new ScriptedLlm().thenThrow(new LlmException(LlmException.HTTP_ERROR, "LLM 服务返回 HTTP 401")))
                .run(initial(), ctx(), AgentListener.NOOP, () -> false);
        assertThat(failed.status()).isEqualTo("failed");
        assertThat(failed.answer()).isEqualTo(AgentRunner.FAILED_ANSWER).doesNotContain("401");
    }

    @Test
    void runTimeoutStopsBeforeNextStep() {
        props.setRunTimeoutSeconds(0);
        ScriptedLlm llm = new ScriptedLlm().then(answer("never", null));
        AgentRunResult r = runner(llm).run(initial(), ctx(), AgentListener.NOOP, () -> false);
        assertThat(r.status()).isEqualTo("timeout");
        assertThat(llm.received).isEmpty();
    }

    @Test
    void cancellationStopsLoop() {
        ScriptedLlm llm = new ScriptedLlm().then(answer("never", null));
        AgentRunResult r = runner(llm).run(initial(), ctx(), AgentListener.NOOP, () -> true);
        assertThat(r.status()).isEqualTo("cancelled");
        assertThat(llm.received).isEmpty();
    }

    @Test
    void streamingListenerReceivesEventsAndDeltas() {
        ScriptedLlm llm = new ScriptedLlm()
                .then(call("c1", "echo", "{\"text\":\"x\"}", null))
                .then(answer("final text", null));
        List<String> events = new ArrayList<>();
        AgentListener listener = new AgentListener() {
            @Override
            public void onStep(int step) {
                events.add("step" + step);
            }

            @Override
            public void onToolCall(int step, String toolName, String argumentsPreview) {
                events.add("call:" + toolName);
            }

            @Override
            public void onToolResult(int step, String toolName, boolean ok, String errorCode, long latencyMs) {
                events.add("result:" + ok);
            }

            @Override
            public void onDelta(String text) {
                events.add("delta:" + text);
            }

            @Override
            public boolean streaming() {
                return true;
            }
        };
        AgentRunResult r = runner(llm).run(initial(), ctx(), listener, () -> false);
        assertThat(r.status()).isEqualTo("succeeded");
        assertThat(llm.streamFlags).containsOnly(true);
        assertThat(events).containsExactly("step1", "call:echo", "result:true", "step2", "delta:final text");
    }

    // ---- review 修复回归 ----

    @Test
    void stopsAtMaxStepsWithFinalStepNoteAndNoExtraToolExecution() {
        props.setMaxSteps(3);
        props.setMaxToolCalls(100);
        ScriptedLlm llm = new ScriptedLlm();
        for (int i = 0; i < 10; i++) {
            llm.then(call("c" + i, "echo", "{\"text\":\"loop\"}", new LlmUsage(1, 1, 2)));
        }
        AgentRunResult r = runner(llm).run(initial(), ctx(), AgentListener.NOOP, () -> false);
        assertThat(r.fallback()).isTrue();
        // 最后一步仍要求工具：不执行，echo 只在前两步各执行一次
        assertThat(echoCalls.get()).isEqualTo(2);
        List<LlmMessage> last = llm.received.get(2);
        assertThat(last.get(last.size() - 1).role()).isEqualTo("user");
        assertThat(last.get(last.size() - 1).content()).isEqualTo(AgentRunner.FINAL_STEP_NOTE);
        assertThat(last.get(last.size() - 2).role()).isEqualTo("tool");
    }

    @Test
    void finalStepForcedAnswerKeepsLastToolResults() {
        props.setMaxSteps(2);
        ScriptedLlm llm = new ScriptedLlm()
                .then(call("c1", "echo", "{\"text\":\"hello\"}", null))
                .then(answer("根据工具结果：hello", null));
        AgentRunResult r = runner(llm).run(initial(), ctx(), AgentListener.NOOP, () -> false);
        assertThat(r.status()).isEqualTo("max_steps");
        assertThat(r.errorCode()).isEqualTo("max_steps_reached");
        assertThat(r.answer()).isEqualTo("根据工具结果：hello");
        assertThat(r.fallback()).isFalse();
        List<LlmMessage> second = llm.received.get(1);
        assertThat(second).anySatisfy(m -> assertThat(m.content()).contains("\"echo\":\"hello\""));
    }

    @Test
    void directAnswerWithoutTools() {
        ScriptedLlm llm = new ScriptedLlm().then(answer("你好", new LlmUsage(3, 2, 5)));
        AgentRunResult r = runner(llm).run(initial(), ctx(), AgentListener.NOOP, () -> false);
        assertThat(r.status()).isEqualTo("succeeded");
        assertThat(r.steps()).isEqualTo(1);
        assertThat(r.llmCalls()).isEqualTo(1);
        assertThat(r.toolCalls()).isEmpty();
        assertThat(r.fallback()).isFalse();
        // 只有一步时不追加最后一步提示
        assertThat(llm.received.get(0)).hasSize(2);
    }

    @Test
    void llmCallsCountOnlySuccessfulResponses() {
        ScriptedLlm llm = new ScriptedLlm()
                .then(call("c1", "echo", "{\"text\":\"x\"}", null))
                .thenThrow(new LlmException(LlmException.TIMEOUT, "t"));
        AgentRunResult r = runner(llm).run(initial(), ctx(), AgentListener.NOOP, () -> false);
        assertThat(r.status()).isEqualTo("timeout");
        assertThat(r.steps()).isEqualTo(2);
        assertThat(r.llmCalls()).isEqualTo(1);
        assertThat(r.llmFailures()).isEqualTo(1);
        assertThat(r.fallback()).isTrue();
    }

    @Test
    void cancellationIsCheckedBeforeEachToolInSameStep() {
        LlmResponse parallel = new LlmResponse(null, List.of(
                new LlmToolCall("a", "echo", "{\"text\":\"1\"}"),
                new LlmToolCall("b", "echo", "{\"text\":\"2\"}"),
                new LlmToolCall("c", "echo", "{\"text\":\"3\"}")), "tool_calls", null);
        ScriptedLlm llm = new ScriptedLlm().then(parallel).then(answer("never", null));
        AgentRunResult r = runner(llm).run(initial(), ctx(), AgentListener.NOOP, () -> echoCalls.get() >= 1);
        assertThat(r.status()).isEqualTo("cancelled");
        assertThat(echoCalls.get()).isEqualTo(1);
        assertThat(r.toolCalls()).hasSize(1);
        assertThat(llm.received).hasSize(1);
    }

    @Test
    void runDeadlineBoundsEachToolInSameStep() {
        props.setRunTimeoutSeconds(1);
        props.setToolTimeoutSeconds(10);
        LlmResponse parallel = new LlmResponse(null, List.of(
                new LlmToolCall("a", "slow", "{}"),
                new LlmToolCall("b", "echo", "{\"text\":\"x\"}")), "tool_calls", null);
        ScriptedLlm llm = new ScriptedLlm().then(parallel).then(answer("never", null));
        long t0 = System.nanoTime();
        AgentRunResult r = runner(llm).run(initial(), ctx(), AgentListener.NOOP, () -> false);
        Duration elapsed = Duration.ofNanos(System.nanoTime() - t0);
        // slow 的等待 = min(单工具 10s, 剩余总时长 ~1s)；之后的 echo 不再执行
        assertThat(elapsed).isLessThan(Duration.ofSeconds(3));
        assertThat(r.toolCalls()).extracting(AgentRunResult.ToolCallRecord::errorCode)
                .containsExactly("tool_timeout", "run_timeout");
        assertThat(echoCalls.get()).isZero();
        assertThat(r.status()).isEqualTo("timeout");
        assertThat(llm.received).hasSize(1);
    }

    @Test
    void writeToolRunsSynchronouslySoResultMatchesSideEffect() {
        props.setToolTimeoutSeconds(1);
        AtomicInteger proposals = new AtomicInteger();
        AgentTool slowWrite = new AgentTool() {
            @Override
            public String name() {
                return "slow_write";
            }

            @Override
            public String description() {
                return "propose slowly";
            }

            @Override
            public ObjectNode parameters() {
                return ToolArgs.schema();
            }

            @Override
            public boolean isWrite() {
                return true;
            }

            @Override
            public Object execute(ToolContext ctx, JsonNode args) {
                try {
                    Thread.sleep(1_500);
                } catch (InterruptedException ex) {
                    Thread.currentThread().interrupt();
                }
                proposals.incrementAndGet();
                return Map.of("pending", true);
            }
        };
        ScriptedLlm llm = new ScriptedLlm().then(call("w1", "slow_write", "{}", null)).then(answer("请确认", null));
        AgentRunner r = new AgentRunner(llm, new ToolRegistry(List.of(slowWrite)), props);
        AgentRunResult res = r.run(initial(), ctx(), AgentListener.NOOP, () -> false);
        // 写工具不会出现"模型收到 tool_timeout、后台却已生成提议"的不一致：结果与副作用一致
        assertThat(res.toolCalls().get(0).ok()).isTrue();
        assertThat(proposals.get()).isEqualTo(1);
        String toolMsg = llm.received.get(1).get(llm.received.get(1).size() - 1).content();
        assertThat(toolMsg).contains("\"ok\":true").contains("\"pending\":true");
    }

    @Test
    void timedOutReadToolCannotPolluteToolContextSources() throws Exception {
        props.setToolTimeoutSeconds(1);
        java.util.concurrent.CountDownLatch attemptedWrite = new java.util.concurrent.CountDownLatch(1);
        AgentTool lateSourceTool = new AgentTool() {
            @Override
            public String name() {
                return "late_source";
            }

            @Override
            public String description() {
                return "adds source after timeout";
            }

            @Override
            public ObjectNode parameters() {
                return ToolArgs.schema();
            }

            @Override
            public Object execute(ToolContext ctx, JsonNode args) {
                // 先模拟在超时边界前不响应中断，随后尝试写入 source
                long end = System.nanoTime() + java.util.concurrent.TimeUnit.MILLISECONDS.toNanos(1_250);
                while (System.nanoTime() < end) {
                    try {
                        Thread.sleep(50);
                    } catch (InterruptedException ignored) {
                        // 刻意吞掉中断，验证 guarded ToolContext 仍能阻止迟到写入
                    }
                }
                try {
                    ctx.addSource(Map.of("chunk_id", 999L, "filename", "leaked.md"));
                } finally {
                    attemptedWrite.countDown();
                }
                return Map.of("ok", true);
            }
        };
        ScriptedLlm llm = new ScriptedLlm()
                .then(call("c1", "late_source", "{}", null))
                .then(answer("检索超时了", null));
        ToolContext ctx = ctx();
        AgentRunResult res = new AgentRunner(llm, new ToolRegistry(List.of(lateSourceTool)), props)
                .run(initial(), ctx, AgentListener.NOOP, () -> false);

        assertThat(res.toolCalls().get(0).errorCode()).isEqualTo("tool_timeout");
        assertThat(attemptedWrite.await(3, java.util.concurrent.TimeUnit.SECONDS)).isTrue();
        assertThat(ctx.sources()).isEmpty();
    }

    @Test
    void toolContextDeduplicatesIntegerAndLongChunkIds() {
        ToolContext ctx = ctx();
        int ref1 = ctx.addSource(Map.of("chunk_id", Integer.valueOf(501), "filename", "a.md"));
        int ref2 = ctx.addSource(Map.of("chunk_id", Long.valueOf(501L), "filename", "a.md"));
        assertThat(ref1).isEqualTo(1);
        assertThat(ref2).isEqualTo(1);
        assertThat(ctx.sources()).hasSize(1);
    }

    @Test
    void runDeadlineExpiredInMultiToolStepSkipsOnToolCallEvent() {
        props.setRunTimeoutSeconds(1);
        props.setToolTimeoutSeconds(10);
        LlmResponse parallel = new LlmResponse(null, List.of(
                new LlmToolCall("a", "slow", "{}"),
                new LlmToolCall("b", "echo", "{\"text\":\"x\"}")), "tool_calls", null);
        ScriptedLlm llm = new ScriptedLlm().then(parallel).then(answer("never", null));
        List<String> calledEvents = new ArrayList<>();
        AgentListener listener = new AgentListener() {
            @Override
            public void onToolCall(int step, String toolName, String argumentsPreview) {
                calledEvents.add(toolName);
            }
        };
        AgentRunResult r = runner(llm).run(initial(), ctx(), listener, () -> false);
        assertThat(r.status()).isEqualTo("timeout");
        assertThat(calledEvents).containsExactly("slow");
        assertThat(r.toolCalls()).extracting(AgentRunResult.ToolCallRecord::errorCode)
                .containsExactly("tool_timeout", "run_timeout");
    }

    @Test
    void maxStepsBelowTwoIsRejectedByValidationAndClampedAtRuntime() {
        try (var factory = jakarta.validation.Validation.buildDefaultValidatorFactory()) {
            AgentProperties invalid = new AgentProperties();
            invalid.setMaxSteps(1);
            var violations = factory.getValidator().validate(invalid);
            assertThat(violations).anySatisfy(v -> assertThat(v.getPropertyPath().toString()).isEqualTo("maxSteps"));
        }
        // 即使绕过 Spring 校验直接传 maxSteps=1，AgentRunner 也保底 2 步，避免第 1 步一个工具都调不了
        props.setMaxSteps(1);
        ScriptedLlm llm = new ScriptedLlm()
                .then(call("c1", "echo", "{\"text\":\"ok\"}", null))
                .then(answer("汇总答案", null));
        AgentRunResult r = runner(llm).run(initial(), ctx(), AgentListener.NOOP, () -> false);
        assertThat(echoCalls.get()).isEqualTo(1);
        assertThat(r.answer()).isEqualTo("汇总答案");
        assertThat(r.fallback()).isFalse();
    }

    // ---- finish_reason / 空回答校验 ----

    private static LlmResponse answerWith(String text, String finishReason) {
        return new LlmResponse(text, List.of(), finishReason, null);
    }

    private AgentRunResult runOne(LlmResponse resp) {
        return runner(new ScriptedLlm().then(resp)).run(initial(), ctx(), AgentListener.NOOP, () -> false);
    }

    @Test
    void lengthFinishReasonWithPartialContentKeepsPartialButMarksFailed() {
        AgentRunResult r = runOne(answerWith("部分回答，后面被截", "length"));
        assertThat(r.status()).isEqualTo("failed");
        assertThat(r.errorCode()).isEqualTo("output_truncated");
        // 部分输出是模型原文：保留返回给用户，fallback=false（流式下已通过 delta 发出，不再补发）
        assertThat(r.answer()).isEqualTo("部分回答，后面被截");
        assertThat(r.fallback()).isFalse();
    }

    @Test
    void lengthFinishReasonWithEmptyContentReturnsTruncatedFallback() {
        for (String content : new String[]{null, "", "   \n"}) {
            AgentRunResult r = runOne(answerWith(content, "length"));
            assertThat(r.status()).isEqualTo("failed");
            assertThat(r.errorCode()).isEqualTo("output_truncated");
            assertThat(r.answer()).isEqualTo(AgentRunner.OUTPUT_TRUNCATED_ANSWER);
            assertThat(r.fallback()).isTrue();
        }
    }

    @Test
    void contentFilterFinishReasonNeverReturnsModelContent() {
        for (String content : new String[]{null, "", "被过滤前的部分内容"}) {
            AgentRunResult r = runOne(answerWith(content, "content_filter"));
            assertThat(r.status()).isEqualTo("failed");
            assertThat(r.errorCode()).isEqualTo("content_filtered");
            assertThat(r.answer()).isEqualTo(AgentRunner.CONTENT_FILTERED_ANSWER);
            assertThat(r.fallback()).isTrue();
        }
    }

    @Test
    void blankContentIsEmptyResponseEvenWhenFinishReasonIsStopOrNull() {
        for (String finish : new String[]{"stop", null}) {
            for (String content : new String[]{null, "", " \t\n "}) {
                AgentRunResult r = runOne(answerWith(content, finish));
                assertThat(r.status()).as("finish=%s content=%s", finish, content).isEqualTo("failed");
                assertThat(r.errorCode()).isEqualTo("empty_response");
                assertThat(r.answer()).isEqualTo(AgentRunner.EMPTY_RESPONSE_ANSWER);
                assertThat(r.fallback()).isTrue();
            }
        }
    }

    @Test
    void normalStopOrNullFinishReasonWithContentStillSucceeds() {
        for (String finish : new String[]{"stop", null}) {
            AgentRunResult r = runOne(answerWith("  正常回答  ", finish));
            assertThat(r.status()).isEqualTo("succeeded");
            assertThat(r.errorCode()).isNull();
            assertThat(r.answer()).isEqualTo("正常回答");
            assertThat(r.fallback()).isFalse();
        }
    }

    @Test
    void finalStepForcedAnswerAlsoChecksFinishReasonAndEmptyContent() {
        props.setMaxSteps(2);
        // 最后一步被截断：不能当作 max_steps 下的正常作答
        ScriptedLlm truncated = new ScriptedLlm()
                .then(call("c1", "echo", "{\"text\":\"hello\"}", null))
                .then(answerWith("根据工具结果：hel", "length"));
        AgentRunResult r = runner(truncated).run(initial(), ctx(), AgentListener.NOOP, () -> false);
        assertThat(r.status()).isEqualTo("failed");
        assertThat(r.errorCode()).isEqualTo("output_truncated");
        assertThat(r.answer()).isEqualTo("根据工具结果：hel");
        assertThat(r.fallback()).isFalse();

        ScriptedLlm filtered = new ScriptedLlm()
                .then(call("c1", "echo", "{\"text\":\"hello\"}", null))
                .then(answerWith("xxx", "content_filter"));
        r = runner(filtered).run(initial(), ctx(), AgentListener.NOOP, () -> false);
        assertThat(r.status()).isEqualTo("failed");
        assertThat(r.errorCode()).isEqualTo("content_filtered");
        assertThat(r.fallback()).isTrue();

        // 最后一步空回答：保持原有 max_steps 兜底语义
        ScriptedLlm empty = new ScriptedLlm()
                .then(call("c1", "echo", "{\"text\":\"hello\"}", null))
                .then(answerWith("  ", "stop"));
        r = runner(empty).run(initial(), ctx(), AgentListener.NOOP, () -> false);
        assertThat(r.status()).isEqualTo("max_steps");
        assertThat(r.errorCode()).isEqualTo("max_steps_reached");
        assertThat(r.answer()).isEqualTo(AgentRunner.MAX_STEPS_ANSWER);
        assertThat(r.fallback()).isTrue();
    }

    @Test
    void truncatedPartialAnswerIsStreamedOnceAndNotResentAsFallback() {
        List<String> deltas = new ArrayList<>();
        AgentListener listener = new AgentListener() {
            @Override
            public void onDelta(String text) {
                deltas.add(text);
            }

            @Override
            public boolean streaming() {
                return true;
            }
        };
        AgentRunResult r = runner(new ScriptedLlm().then(answerWith("部分回答", "length")))
                .run(initial(), ctx(), listener, () -> false);
        assertThat(deltas).containsExactly("部分回答");
        assertThat(r.fallback()).isFalse();
        assertThat(r.errorCode()).isEqualTo("output_truncated");
    }
}
