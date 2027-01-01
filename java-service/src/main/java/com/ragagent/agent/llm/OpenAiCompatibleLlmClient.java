package com.ragagent.agent.llm;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;
import com.ragagent.config.AgentProperties;
import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpHeaders;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.net.http.HttpTimeoutException;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.time.ZonedDateTime;
import java.time.format.DateTimeFormatter;
import java.time.format.DateTimeParseException;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.Locale;
import java.util.TreeMap;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Consumer;
import java.util.stream.Stream;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * 手写的 OpenAI 兼容 Chat Completions 单节点执行器（function calling + 可选 SSE 流式）。
 *
 * <p>只依赖 JDK HttpClient + Jackson：请求/响应都用 JsonNode 显式构造，不受全局 SNAKE_CASE 命名策略影响；
 * 日志中从不输出请求头与 api-key。Spring 容器内由 {@link ResilientRoutingLlmClient} 统一包装为唯一 {@link LlmClient} Bean。
 */
public class OpenAiCompatibleLlmClient implements LlmClient, AutoCloseable {

    private static final Logger log = LoggerFactory.getLogger(OpenAiCompatibleLlmClient.class);
    private static final ObjectMapper JSON = new ObjectMapper();
    private static final long ERROR_PREVIEW_MAX_NANOS = TimeUnit.SECONDS.toNanos(3);
    private static final long MAX_PARSED_RETRY_AFTER_MS = 60_000L;

    public record EndpointConfig(
            String name,
            String baseUrl,
            String apiKey,
            String model,
            double temperature
    ) {
    }

    private final EndpointConfig endpoint;
    private final HttpClient httpClient;
    private final ExecutorService streamReaders;
    private final boolean ownsResources;

    public OpenAiCompatibleLlmClient(AgentProperties properties) {
        this(
                new EndpointConfig(
                        "primary",
                        properties.getBaseUrl(),
                        properties.getApiKey(),
                        properties.getModel(),
                        properties.getTemperature()
                ),
                HttpClient.newBuilder()
                        .version(HttpClient.Version.HTTP_1_1)
                        .connectTimeout(Duration.ofSeconds(properties.getConnectTimeoutSeconds()))
                        .build(),
                Executors.newVirtualThreadPerTaskExecutor(),
                true
        );
    }

    public OpenAiCompatibleLlmClient(
            EndpointConfig endpoint,
            HttpClient sharedHttpClient,
            ExecutorService sharedStreamReaders,
            boolean ownsResources
    ) {
        this.endpoint = endpoint;
        this.httpClient = sharedHttpClient;
        this.streamReaders = sharedStreamReaders;
        this.ownsResources = ownsResources;
    }

    @Override
    public void close() {
        if (ownsResources) {
            streamReaders.shutdownNow();
            httpClient.close();
        }
    }

    public EndpointConfig endpoint() {
        return endpoint;
    }

    @Override
    public String modelName() {
        return endpoint.model();
    }

    @Override
    public LlmResponse chat(List<LlmMessage> messages, List<LlmToolSpec> tools, Duration timeout, Consumer<String> onDelta) {
        if (timeout == null || timeout.isZero() || timeout.isNegative()) {
            throw new LlmException(LlmException.TIMEOUT, "LLM 调用超时");
        }
        boolean stream = onDelta != null;
        String body = buildRequestBody(messages, tools, stream);
        String url = endpoint.baseUrl().replaceAll("/+$", "") + "/chat/completions";
        HttpRequest request = HttpRequest.newBuilder(URI.create(url))
                .timeout(timeout)
                .header("Content-Type", "application/json")
                .header("Accept", stream ? "text/event-stream" : "application/json")
                .header("Authorization", "Bearer " + endpoint.apiKey())
                .POST(HttpRequest.BodyPublishers.ofString(body, StandardCharsets.UTF_8))
                .build();
        long deadline = System.nanoTime() + timeout.toNanos();
        try {
            if (stream) {
                HttpResponse<Stream<String>> resp = await(
                        httpClient.sendAsync(request, HttpResponse.BodyHandlers.ofLines()), timeout);
                if (resp.statusCode() / 100 != 2) {
                    String preview = previewLines(resp.body(), deadline);
                    throw httpError(resp.statusCode(), preview, resp.headers());
                }
                return readStreamWithDeadline(resp.body(), onDelta, deadline)
                        .withRoutingMeta(endpoint.model(), endpoint.name(), false, 1);
            }
            HttpResponse<String> resp = await(
                    httpClient.sendAsync(request, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8)), timeout);
            if (resp.statusCode() / 100 != 2) {
                throw httpError(resp.statusCode(), resp.body(), resp.headers());
            }
            return parseCompletion(JSON.readTree(resp.body()))
                    .withRoutingMeta(endpoint.model(), endpoint.name(), false, 1);
        } catch (LlmException ex) {
            throw ex;
        } catch (IOException ex) {
            throw new LlmException(LlmException.BAD_RESPONSE, "LLM 响应解析失败", ex);
        }
    }

    String buildRequestBody(List<LlmMessage> messages, List<LlmToolSpec> tools, boolean stream) {
        ObjectNode root = JSON.createObjectNode();
        root.put("model", endpoint.model());
        root.put("temperature", resolveTemperature(endpoint.model(), endpoint.temperature()));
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
     * 逐行读取放在虚拟线程里按剩余截止时间限时等待；同时记录是否已向下游发出首个增量字节，
     * 保证路由层严守"首字节后绝不静默重试或故障转移"的安全不变量。
     */
    LlmResponse readStreamWithDeadline(Stream<String> lines, Consumer<String> onDelta, long deadlineNanos) {
        Object deltaLock = new Object();
        AtomicBoolean abandoned = new AtomicBoolean(false);
        AtomicBoolean firstDeltaEmitted = new AtomicBoolean(false);
        Consumer<String> guarded = piece -> {
            synchronized (deltaLock) {
                if (!abandoned.get()) {
                    firstDeltaEmitted.set(true);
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
            LlmException err = new LlmException(LlmException.TIMEOUT, "LLM 流式响应超时");
            throw firstDeltaEmitted.get() ? err.withAfterFirstDelta() : err;
        } catch (InterruptedException ex) {
            abandon(deltaLock, abandoned, lines, reader);
            Thread.currentThread().interrupt();
            LlmException err = new LlmException(LlmException.TIMEOUT, "LLM 流式读取被中断");
            throw firstDeltaEmitted.get() ? err.withAfterFirstDelta() : err;
        } catch (ExecutionException ex) {
            Throwable cause = ex.getCause();
            LlmException mapped;
            if (cause instanceof LlmException le) {
                mapped = le;
            } else if (cause instanceof IOException) {
                mapped = new LlmException(LlmException.BAD_RESPONSE, "LLM 响应解析失败", cause);
            } else {
                mapped = new LlmException(LlmException.NETWORK, "LLM 流式连接中断", cause != null ? cause : ex);
            }
            throw firstDeltaEmitted.get() ? mapped.withAfterFirstDelta() : mapped;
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

    static double resolveTemperature(String model, double requested) {
        if (model != null) {
            String lower = model.trim().toLowerCase(Locale.ROOT);
            if (lower.startsWith("kimi-k3") || lower.startsWith("kimi-k2")) {
                return 1.0;
            }
        }
        return requested;
    }

    static LlmErrorKind classifyHttpError(int status, String body) {
        if (status == 429) {
            return LlmErrorKind.RATE_LIMITED;
        }
        if (status == 408 || status >= 500) {
            return LlmErrorKind.UPSTREAM_5XX;
        }
        if (status == 401 || status == 403) {
            return LlmErrorKind.AUTH_ERROR;
        }
        String lower = body == null ? "" : body.toLowerCase(Locale.ROOT);
        if (lower.contains("context_length") || lower.contains("maximum context length") || lower.contains("too many tokens")) {
            return LlmErrorKind.CONTEXT_LENGTH_EXCEEDED;
        }
        if (lower.contains("content_filter") || lower.contains("content_policy") || lower.contains("content management policy")) {
            return LlmErrorKind.CONTENT_FILTER;
        }
        return LlmErrorKind.BAD_REQUEST;
    }

    static Long parseRetryAfterMs(HttpHeaders headers) {
        if (headers == null) {
            return null;
        }
        String raw = headers.firstValue("Retry-After").orElse(null);
        if (raw == null || raw.isBlank()) {
            return null;
        }
        String trimmed = raw.trim();
        try {
            double seconds = Double.parseDouble(trimmed);
            if (seconds < 0) {
                return 0L;
            }
            return Math.min(MAX_PARSED_RETRY_AFTER_MS, (long) (seconds * 1000.0));
        } catch (NumberFormatException ignored) {
            // 尝试 RFC 1123 HTTP-date 格式
        }
        try {
            ZonedDateTime target = ZonedDateTime.parse(trimmed, DateTimeFormatter.RFC_1123_DATE_TIME);
            long deltaMs = target.toInstant().toEpochMilli() - System.currentTimeMillis();
            return Math.max(0L, Math.min(MAX_PARSED_RETRY_AFTER_MS, deltaMs));
        } catch (DateTimeParseException ignored) {
            return null;
        }
    }

    private LlmException httpError(int status, String body, HttpHeaders headers) {
        String preview = body == null ? "" : body.replaceAll("\\s+", " ");
        // 兜底脱敏：有些供应商会在错误信息里回显 key 片段
        preview = preview.replaceAll("sk-[A-Za-z0-9_\\-]{4,}", "sk-***");
        if (preview.length() > 300) {
            preview = preview.substring(0, 300);
        }
        LlmErrorKind kind = classifyHttpError(status, body);
        Long retryAfterMs = parseRetryAfterMs(headers);
        log.warn("LLM target={} HTTP {} kind={} retry_after_ms={}: {}",
                endpoint.name(), status, kind.metricTag(), retryAfterMs, preview);
        return LlmException.httpError(status, kind, retryAfterMs);
    }
}
