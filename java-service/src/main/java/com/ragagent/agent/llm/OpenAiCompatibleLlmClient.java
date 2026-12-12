package com.ragagent.agent.llm;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;
import com.ragagent.config.AgentProperties;
import jakarta.annotation.PreDestroy;
import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.net.http.HttpTimeoutException;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.TreeMap;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.function.Consumer;
import java.util.stream.Stream;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Component;

/**
 * 手写的 OpenAI 兼容 Chat Completions 客户端（function calling + 可选 SSE 流式）。
 *
 * <p>只依赖 JDK HttpClient + Jackson：请求/响应都用 JsonNode 显式构造，
 * 不受全局 SNAKE_CASE 命名策略影响；日志中从不输出请求头与 api-key。
 */
@Component
public class OpenAiCompatibleLlmClient implements LlmClient {

    private static final Logger log = LoggerFactory.getLogger(OpenAiCompatibleLlmClient.class);
    private static final ObjectMapper JSON = new ObjectMapper();
    private static final long ERROR_PREVIEW_MAX_NANOS = TimeUnit.SECONDS.toNanos(3);

    private final AgentProperties properties;
    private final HttpClient httpClient;
    private final ExecutorService streamReaders = Executors.newVirtualThreadPerTaskExecutor();

    public OpenAiCompatibleLlmClient(AgentProperties properties) {
        this.properties = properties;
        this.httpClient = HttpClient.newBuilder()
                .version(HttpClient.Version.HTTP_1_1)
                .connectTimeout(Duration.ofSeconds(properties.getConnectTimeoutSeconds()))
                .build();
    }

    @PreDestroy
    void shutdown() {
        streamReaders.shutdownNow();
        httpClient.close();
    }

    @Override
    public String modelName() {
        return properties.getModel();
    }

    @Override
    public LlmResponse chat(List<LlmMessage> messages, List<LlmToolSpec> tools, Duration timeout, Consumer<String> onDelta) {
        if (timeout == null || timeout.isZero() || timeout.isNegative()) {
            throw new LlmException(LlmException.TIMEOUT, "LLM 调用超时");
        }
        boolean stream = onDelta != null;
        String body = buildRequestBody(messages, tools, stream);
        String url = properties.getBaseUrl().replaceAll("/+$", "") + "/chat/completions";
        HttpRequest request = HttpRequest.newBuilder(URI.create(url))
                .timeout(timeout)
                .header("Content-Type", "application/json")
                .header("Accept", stream ? "text/event-stream" : "application/json")
                .header("Authorization", "Bearer " + properties.getApiKey())
                .POST(HttpRequest.BodyPublishers.ofString(body, StandardCharsets.UTF_8))
                .build();
        long deadline = System.nanoTime() + timeout.toNanos();
        try {
            if (stream) {
                HttpResponse<Stream<String>> resp = await(
                        httpClient.sendAsync(request, HttpResponse.BodyHandlers.ofLines()), timeout);
                if (resp.statusCode() / 100 != 2) {
                    String preview = previewLines(resp.body(), deadline);
                    throw httpError(resp.statusCode(), preview);
                }
                return readStreamWithDeadline(resp.body(), onDelta, deadline);
            }
            HttpResponse<String> resp = await(
                    httpClient.sendAsync(request, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8)), timeout);
            if (resp.statusCode() / 100 != 2) {
                throw httpError(resp.statusCode(), resp.body());
            }
            return parseCompletion(JSON.readTree(resp.body()));
        } catch (LlmException ex) {
            throw ex;
        } catch (IOException ex) {
            throw new LlmException(LlmException.BAD_RESPONSE, "LLM 响应解析失败", ex);
        }
    }

    String buildRequestBody(List<LlmMessage> messages, List<LlmToolSpec> tools, boolean stream) {
        ObjectNode root = JSON.createObjectNode();
        root.put("model", properties.getModel());
        root.put("temperature", properties.getTemperature());
        root.put("stream", stream);
        if (stream) {
            root.putObject("stream_options").put("include_usage", true);
        }
        ArrayNode msgs = root.putArray("messages");
        for (LlmMessage m : messages) {
            ObjectNode node = msgs.addObject();
            node.put("role", m.role());
            if (m.content() != null) {
                node.put("content", m.content());
            } else {
                node.putNull("content");
            }
            if (m.toolCallId() != null) {
                node.put("tool_call_id", m.toolCallId());
            }
            if (m.toolCalls() != null && !m.toolCalls().isEmpty()) {
                ArrayNode calls = node.putArray("tool_calls");
                for (LlmToolCall call : m.toolCalls()) {
                    ObjectNode c = calls.addObject();
                    c.put("id", call.id());
                    c.put("type", "function");
                    ObjectNode fn = c.putObject("function");
                    fn.put("name", call.name());
                    fn.put("arguments", call.arguments() == null ? "{}" : call.arguments());
                }
            }
        }
        if (tools != null && !tools.isEmpty()) {
            ArrayNode toolArr = root.putArray("tools");
            for (LlmToolSpec spec : tools) {
                ObjectNode t = toolArr.addObject();
                t.put("type", "function");
                ObjectNode fn = t.putObject("function");
                fn.put("name", spec.name());
                fn.put("description", spec.description());
                fn.set("parameters", spec.parameters());
            }
        }
        try {
            return JSON.writeValueAsString(root);
        } catch (IOException ex) {
            throw new LlmException(LlmException.BAD_RESPONSE, "构造 LLM 请求失败", ex);
        }
    }

    static LlmResponse parseCompletion(JsonNode root) {
        JsonNode choice = root.path("choices").path(0);
        if (choice.isMissingNode()) {
            throw new LlmException(LlmException.BAD_RESPONSE, "LLM 响应缺少 choices");
        }
        JsonNode message = choice.path("message");
        String content = message.hasNonNull("content") ? message.get("content").asText() : null;
        List<LlmToolCall> calls = new ArrayList<>();
        for (JsonNode c : message.path("tool_calls")) {
            JsonNode fn = c.path("function");
            calls.add(new LlmToolCall(c.path("id").asText(null), fn.path("name").asText(""),
                    fn.path("arguments").asText("")));
        }
        return new LlmResponse(content, calls, choice.path("finish_reason").asText(null), parseUsage(root.path("usage")));
    }

    static LlmUsage parseUsage(JsonNode usage) {
        if (usage == null || usage.isMissingNode() || usage.isNull()) {
            return null;
        }
        return new LlmUsage(intOrNull(usage, "prompt_tokens"), intOrNull(usage, "completion_tokens"),
                intOrNull(usage, "total_tokens"));
    }

    private static Integer intOrNull(JsonNode node, String field) {
        JsonNode v = node.get(field);
        return v != null && v.canConvertToInt() ? v.asInt() : null;
    }

    /**
     * JDK HttpClient 的 request timeout 只覆盖到收到响应头为止，不覆盖响应体：
     * 上游发完头/首帧后卡住时，it.next() 会无限阻塞。所以逐行读取放到单独的虚拟线程里，
     * 当前线程用"剩余时间"等待；超时则关闭 Stream（取消订阅）+ 中断读线程，并抛 TIMEOUT。
     */
    LlmResponse readStreamWithDeadline(Stream<String> lines, Consumer<String> onDelta, long deadlineNanos) {
        Object deltaLock = new Object();
        AtomicBoolean abandoned = new AtomicBoolean(false);
        Consumer<String> guarded = piece -> {
            synchronized (deltaLock) {
                if (!abandoned.get()) {
                    onDelta.accept(piece);
                }
            }
        };
        Future<LlmResponse> reader = streamReaders.submit(() -> parseStream(lines, guarded, deadlineNanos));
        try {
            long remaining = Math.max(0L, deadlineNanos - System.nanoTime());
            return reader.get(remaining, TimeUnit.NANOSECONDS);
        } catch (TimeoutException ex) {
            abandon(deltaLock, abandoned, lines, reader);
            throw new LlmException(LlmException.TIMEOUT, "LLM 流式响应超时");
        } catch (InterruptedException ex) {
            abandon(deltaLock, abandoned, lines, reader);
            Thread.currentThread().interrupt();
            throw new LlmException(LlmException.TIMEOUT, "LLM 流式读取被中断");
        } catch (ExecutionException ex) {
            Throwable cause = ex.getCause();
            if (cause instanceof LlmException le) {
                throw le;
            }
            if (cause instanceof IOException) {
                throw new LlmException(LlmException.BAD_RESPONSE, "LLM 响应解析失败", cause);
            }
            throw new LlmException(LlmException.NETWORK, "LLM 流式连接中断", cause != null ? cause : ex);
        }
    }

    private static void abandon(Object deltaLock, AtomicBoolean abandoned, Stream<String> lines, Future<?> reader) {
        synchronized (deltaLock) {
            abandoned.set(true);
        }
        try {
            lines.close();
        } catch (RuntimeException closeEx) {
            log.debug("Close LLM stream ignored: {}", closeEx.getMessage());
        }
        reader.cancel(true);
    }

    static LlmResponse parseStream(Stream<String> lines, Consumer<String> onDelta, long deadlineNanos) throws IOException {
        StringBuilder content = new StringBuilder();
        TreeMap<Integer, String[]> calls = new TreeMap<>();
        String finishReason = null;
        LlmUsage usage = null;
        boolean sawContent = false;
        boolean sawDone = false;
        try (lines) {
            Iterator<String> it = lines.iterator();
            while (it.hasNext()) {
                if (System.nanoTime() > deadlineNanos) {
                    throw new LlmException(LlmException.TIMEOUT, "LLM 流式响应超时");
                }
                String line = it.next();
                if (!line.startsWith("data:")) {
                    continue;
                }
                String data = line.substring(5).trim();
                if (data.isEmpty()) {
                    continue;
                }
                if ("[DONE]".equals(data)) {
                    sawDone = true;
                    break;
                }
                JsonNode chunk = JSON.readTree(data);
                LlmUsage u = parseUsage(chunk.path("usage"));
                if (u != null) {
                    usage = u;
                }
                JsonNode choice = chunk.path("choices").path(0);
                if (choice.isMissingNode()) {
                    continue;
                }
                if (choice.hasNonNull("finish_reason")) {
                    finishReason = choice.get("finish_reason").asText();
                }
                JsonNode delta = choice.path("delta");
                if (delta.hasNonNull("content")) {
                    String piece = delta.get("content").asText();
                    if (!piece.isEmpty()) {
                        sawContent = true;
                        content.append(piece);
                        onDelta.accept(piece);
                    }
                }
                for (JsonNode tc : delta.path("tool_calls")) {
                    int index = resolveToolCallIndex(tc, calls);
                    String[] acc = calls.computeIfAbsent(index, k -> new String[]{null, "", ""});
                    if (tc.hasNonNull("id")) {
                        acc[0] = tc.get("id").asText();
                    }
                    JsonNode fn = tc.path("function");
                    if (fn.hasNonNull("name")) {
                        acc[1] = acc[1] + fn.get("name").asText();
                    }
                    if (fn.hasNonNull("arguments")) {
                        acc[2] = acc[2] + fn.get("arguments").asText();
                    }
                }
            }
        } catch (java.io.UncheckedIOException ex) {
            throw new LlmException(LlmException.NETWORK, "LLM 流式连接中断", ex);
        }
        if (!sawDone && finishReason == null) {
            throw new LlmException(LlmException.NETWORK, "LLM 流式响应未正常结束");
        }
        List<LlmToolCall> toolCalls = new ArrayList<>();
        for (String[] acc : calls.values()) {
            toolCalls.add(new LlmToolCall(acc[0], acc[1], acc[2]));
        }
        return new LlmResponse(sawContent ? content.toString() : null, toolCalls, finishReason, usage);
    }

    /**
     * 流式 tool_call 分片的归属：有 index 用 index；没有 index 时沿用上一条，
     * 除非分片带了与上一条不同的 id（说明是新调用）。
     */
    static int resolveToolCallIndex(JsonNode tc, TreeMap<Integer, String[]> calls) {
        if (tc.hasNonNull("index") && tc.get("index").canConvertToInt()) {
            return tc.get("index").asInt();
        }
        if (calls.isEmpty()) {
            return 0;
        }
        int last = calls.lastKey();
        String lastId = calls.get(last)[0];
        if (tc.hasNonNull("id") && lastId != null && !lastId.equals(tc.get("id").asText())) {
            return last + 1;
        }
        return last;
    }

    private static <T> T await(CompletableFuture<T> future, Duration timeout) {
        try {
            return future.get(timeout.toNanos(), TimeUnit.NANOSECONDS);
        } catch (TimeoutException ex) {
            future.cancel(true);
            throw new LlmException(LlmException.TIMEOUT, "LLM 调用超时");
        } catch (InterruptedException ex) {
            future.cancel(true);
            Thread.currentThread().interrupt();
            throw new LlmException(LlmException.TIMEOUT, "LLM 调用被中断");
        } catch (ExecutionException ex) {
            Throwable cause = ex.getCause();
            if (cause instanceof HttpTimeoutException) {
                throw new LlmException(LlmException.TIMEOUT, "LLM 调用超时");
            }
            throw new LlmException(LlmException.NETWORK, "LLM 网络请求失败",
                    cause != null ? cause : ex);
        }
    }

    private String previewLines(Stream<String> body, long deadlineNanos) {
        long waitNanos = Math.min(Math.max(0L, deadlineNanos - System.nanoTime()), ERROR_PREVIEW_MAX_NANOS);
        Future<String> reader = streamReaders.submit(() -> {
            try (body) {
                return String.join("\n", body.limit(5).toList());
            }
        });
        try {
            return reader.get(waitNanos, TimeUnit.NANOSECONDS);
        } catch (TimeoutException | ExecutionException ex) {
            try {
                body.close();
            } catch (RuntimeException ignored) {
                // ignore
            }
            reader.cancel(true);
            return "";
        } catch (InterruptedException ex) {
            try {
                body.close();
            } catch (RuntimeException ignored) {
                // ignore
            }
            reader.cancel(true);
            Thread.currentThread().interrupt();
            return "";
        }
    }

    private static LlmException httpError(int status, String body) {
        String preview = body == null ? "" : body.replaceAll("\\s+", " ");
        // 兜底脱敏：有些供应商会在错误信息里回显 key 片段
        preview = preview.replaceAll("sk-[A-Za-z0-9_\\-]{4,}", "sk-***");
        if (preview.length() > 300) {
            preview = preview.substring(0, 300);
        }
        // 响应体可能含供应商错误信息，仅记录到服务端日志（不含请求头/密钥），不回传给前端
        log.warn("LLM HTTP {}: {}", status, preview);
        return new LlmException(LlmException.HTTP_ERROR, "LLM 服务返回 HTTP " + status);
    }
}
