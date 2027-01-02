package com.ragagent.agent.llm;

import com.ragagent.agent.llm.LlmCallOptions.ModelTier;
import com.ragagent.agent.llm.OpenAiCompatibleLlmClient.EndpointConfig;
import com.ragagent.config.AgentProperties;
import com.ragagent.config.AgentProperties.ModelEndpoint;
import com.ragagent.config.AgentProperties.Resilience;
import io.github.resilience4j.bulkhead.Bulkhead;
import io.github.resilience4j.bulkhead.BulkheadConfig;
import io.github.resilience4j.bulkhead.BulkheadRegistry;
import io.github.resilience4j.circuitbreaker.CircuitBreaker;
import io.github.resilience4j.circuitbreaker.CircuitBreakerConfig;
import io.github.resilience4j.circuitbreaker.CircuitBreakerConfig.SlidingWindowType;
import io.github.resilience4j.circuitbreaker.CircuitBreakerRegistry;
import io.github.resilience4j.micrometer.tagged.TaggedBulkheadMetrics;
import io.github.resilience4j.micrometer.tagged.TaggedCircuitBreakerMetrics;
import io.micrometer.core.instrument.MeterRegistry;
import jakarta.annotation.PreDestroy;
import java.net.http.HttpClient;
import java.time.Duration;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.ThreadLocalRandom;
import java.util.concurrent.TimeUnit;
import java.util.function.Consumer;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.ObjectProvider;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Component;

/**
 * 生产级多模型容错路由器（唯一 Spring {@link LlmClient} Bean）：
 * <ul>
 *   <li>为每个模型通道（primary / fallback / fast）挂载独立的 Resilience4j CircuitBreaker 与 Semaphore Bulkhead；</li>
 *   <li>重试与故障转移循环感知调用方剩余截止时间（deadline），避免超过 Agent runTimeout；</li>
 *   <li>区分可重试错误（429 遵从 Retry-After、5xx、超时、网络中断）、单节点故障错误（401/403 直接切备节点）
 *       与客户端业务错误（400/context_length/content_filter 立刻 Fail-fast 且不污染熔断器）；</li>
 *   <li>严守流式首字节不变量：一旦已向下游发出首个增量 delta，严禁重试或切换模型。</li>
 * </ul>
 */
@Component
public class ResilientRoutingLlmClient implements LlmClient {

    private static final Logger log = LoggerFactory.getLogger(ResilientRoutingLlmClient.class);
    private static final long MIN_RETRY_REMAINING_MS = 200L;

    private final AgentProperties properties;
    private final MeterRegistry meterRegistry;
    private final HttpClient sharedHttpClient;
    private final ExecutorService sharedStreamReaders;
    private final CircuitBreakerRegistry cbRegistry;
    private final BulkheadRegistry bulkheadRegistry;
    private final Map<String, TargetSlot> slots = new LinkedHashMap<>();

    @Autowired
    public ResilientRoutingLlmClient(AgentProperties properties, ObjectProvider<MeterRegistry> meterRegistryProvider) {
        this(properties, meterRegistryProvider == null ? null : meterRegistryProvider.getIfAvailable());
    }

    public ResilientRoutingLlmClient(AgentProperties properties, MeterRegistry meterRegistry) {
        this.properties = properties;
        this.meterRegistry = meterRegistry;
        this.sharedHttpClient = HttpClient.newBuilder()
                .version(HttpClient.Version.HTTP_1_1)
                .connectTimeout(Duration.ofSeconds(Math.max(1, properties.getConnectTimeoutSeconds())))
                .build();
        this.sharedStreamReaders = Executors.newVirtualThreadPerTaskExecutor();

        Resilience res = properties.getResilience();
        CircuitBreakerConfig cbConfig = CircuitBreakerConfig.custom()
                .slidingWindowType(SlidingWindowType.COUNT_BASED)
                .slidingWindowSize(res.getCbSlidingWindowSize())
                .minimumNumberOfCalls(res.getCbMinimumCalls())
                .failureRateThreshold(res.getCbFailureRateThreshold())
                .slowCallRateThreshold(res.getCbSlowCallRateThreshold())
                .slowCallDurationThreshold(Duration.ofMillis(res.getCbSlowCallDurationMs()))
                .waitDurationInOpenState(Duration.ofSeconds(res.getCbWaitOpenSeconds()))
                .permittedNumberOfCallsInHalfOpenState(res.getCbHalfOpenCalls())
                .automaticTransitionFromOpenToHalfOpenEnabled(true)
                .build();
        this.cbRegistry = CircuitBreakerRegistry.of(cbConfig);

        BulkheadConfig bhConfig = BulkheadConfig.custom()
                .maxConcurrentCalls(res.getBulkheadMaxConcurrent())
                .maxWaitDuration(Duration.ofMillis(res.getBulkheadMaxWaitMs()))
                .build();
        this.bulkheadRegistry = BulkheadRegistry.of(bhConfig);

        registerSlot(new EndpointConfig(
                "primary",
                properties.getBaseUrl(),
                properties.getApiKey(),
                properties.getModel(),
                properties.getTemperature()
        ));

        ModelEndpoint fallback = properties.getFallback();
        if (fallback != null && fallback.isConfigured()) {
            registerSlot(new EndpointConfig(
                    "fallback",
                    fallback.getBaseUrl(),
                    fallback.getApiKey(),
                    fallback.getModel(),
                    fallback.getTemperature() != null ? fallback.getTemperature() : properties.getTemperature()
            ));
        }

        ModelEndpoint fast = properties.getFast();
        if (fast != null && fast.isConfigured()) {
            registerSlot(new EndpointConfig(
                    "fast",
                    fast.getBaseUrl(),
                    fast.getApiKey(),
                    fast.getModel(),
                    fast.getTemperature() != null ? fast.getTemperature() : properties.getTemperature()
            ));
        }

        if (meterRegistry != null) {
            TaggedCircuitBreakerMetrics.ofCircuitBreakerRegistry(cbRegistry).bindTo(meterRegistry);
            TaggedBulkheadMetrics.ofBulkheadRegistry(bulkheadRegistry).bindTo(meterRegistry);
        }
    }

    private void registerSlot(EndpointConfig cfg) {
        OpenAiCompatibleLlmClient delegate = new OpenAiCompatibleLlmClient(
                cfg, sharedHttpClient, sharedStreamReaders, false);
        CircuitBreaker cb = cbRegistry.circuitBreaker("llm-" + cfg.name());
        cb.getEventPublisher().onStateTransition(event ->
                log.warn("LLM circuit breaker {} transition: {}",
                        cfg.name(), event.getStateTransition()));
        Bulkhead bulkhead = bulkheadRegistry.bulkhead("llm-" + cfg.name());
        slots.put(cfg.name(), new TargetSlot(cfg.name(), cfg.model(), delegate, cb, bulkhead));
    }

    @PreDestroy
    void shutdown() {
        sharedStreamReaders.shutdownNow();
        sharedHttpClient.close();
    }

    @Override
    public String modelName() {
        return properties.getModel();
    }

    @Override
    public LlmResponse chat(
            List<LlmMessage> messages,
            List<LlmToolSpec> tools,
            Duration timeout,
            Consumer<String> onDelta
    ) {
        return chat(messages, tools, timeout, onDelta, LlmCallOptions.primary());
    }

    @Override
    public LlmResponse chat(
            List<LlmMessage> messages,
            List<LlmToolSpec> tools,
            Duration timeout,
            Consumer<String> onDelta,
            LlmCallOptions options
    ) {
        if (timeout == null || timeout.isZero() || timeout.isNegative()) {
            throw new LlmException(LlmException.TIMEOUT, "LLM 调用超时");
        }
        LlmCallOptions resolvedOptions = options == null ? LlmCallOptions.primary() : options;
        List<TargetSlot> routeOrder = resolveRouteOrder(resolvedOptions.tier());
        long deadlineNanos = System.nanoTime() + timeout.toNanos();
        Resilience res = properties.getResilience();
        int maxRetries = Math.max(0, res.getMaxRetriesPerTarget());

        LlmException lastError = null;
        int totalAttempts = 0;

        for (int targetIdx = 0; targetIdx < routeOrder.size(); targetIdx++) {
            TargetSlot slot = routeOrder.get(targetIdx);
            boolean fallbackUsed = targetIdx > 0;

            for (int retry = 0; retry <= maxRetries; retry++) {
                long remainingNanos = deadlineNanos - System.nanoTime();
                if (remainingNanos <= 0) {
                    throw new LlmException(LlmException.TIMEOUT, "LLM 调用超时");
                }

                if (!slot.bulkhead().tryAcquirePermission()) {
                    recordMetric(slot, resolvedOptions.tier(), "bulkhead_full", fallbackUsed);
                    log.warn("LLM target={} bulkhead full, trying next target", slot.name());
                    lastError = new LlmException(
                            LlmException.BULKHEAD_FULL,
                            "LLM 并发已满",
                            null,
                            LlmErrorKind.BULKHEAD_FULL,
                            null,
                            null,
                            false
                    );
                    break;
                }

                boolean cbAcquired = false;
                long attemptStart = System.nanoTime();
                try {
                    if (!slot.circuitBreaker().tryAcquirePermission()) {
                        recordMetric(slot, resolvedOptions.tier(), "circuit_open", fallbackUsed);
                        log.warn("LLM target={} circuit OPEN, skipping target", slot.name());
                        lastError = new LlmException(
                                LlmException.CIRCUIT_OPEN,
                                "LLM 通道熔断保护中",
                                null,
                                LlmErrorKind.CIRCUIT_OPEN,
                                null,
                                null,
                                false
                        );
                        break;
                    }
                    cbAcquired = true;
                    totalAttempts++;

                    long budgetNanos = Math.max(1L, deadlineNanos - System.nanoTime());
                    boolean hasNextTarget = targetIdx + 1 < routeOrder.size();
                    boolean isStreaming = onDelta != null;
                    // 仅对非流式调用在存在备选目标时收紧主通道上限至 65%（预留 35% 兜底窗）；
                    // 流式调用保留完整截止时间，避免已吐出首字的长回复在 65% 处被截断且无法安全切换。
                    long targetCapNanos = (!isStreaming && hasNextTarget && budgetNanos >= TimeUnit.SECONDS.toNanos(2))
                            ? Math.max(TimeUnit.MILLISECONDS.toNanos(500), (long) (budgetNanos * 0.65))
                            : budgetNanos;
                    Duration attemptTimeout = Duration.ofNanos(targetCapNanos);

                    long[] firstDeltaNanos = {-1L};
                    long[] lastChunkNanos = {attemptStart};
                    long[] maxChunkGapNanos = {0L};
                    Consumer<String> wrappedDelta = !isStreaming ? null : piece -> {
                        long now = System.nanoTime();
                        if (firstDeltaNanos[0] < 0) {
                            firstDeltaNanos[0] = now - attemptStart;
                        } else {
                            long gap = now - lastChunkNanos[0];
                            if (gap > maxChunkGapNanos[0]) {
                                maxChunkGapNanos[0] = gap;
                            }
                        }
                        lastChunkNanos[0] = now;
                        onDelta.accept(piece);
                    };

                    LlmResponse response = slot.client().chat(messages, tools, attemptTimeout, wrappedDelta);
                    long totalElapsedNanos = System.nanoTime() - attemptStart;
                    // 流式调用按 max(TTFT, 片间最大卡顿) 计慢调用，与 Python 侧保持完全一致
                    long cbDurationNanos = (isStreaming && firstDeltaNanos[0] >= 0)
                            ? Math.max(firstDeltaNanos[0], maxChunkGapNanos[0])
                            : totalElapsedNanos;
                    slot.circuitBreaker().onSuccess(cbDurationNanos, TimeUnit.NANOSECONDS);
                    recordMetric(slot, resolvedOptions.tier(), "success", fallbackUsed);
                    if (fallbackUsed) {
                        log.info("LLM failover succeeded on target={} model={} after {} attempts",
                                slot.name(), slot.model(), totalAttempts);
                    }
                    return response.withRoutingMeta(slot.model(), slot.name(), fallbackUsed, totalAttempts);
                } catch (LlmException ex) {
                    long elapsed = System.nanoTime() - attemptStart;
                    if (cbAcquired) {
                        if (ex.countsAsBreakerFailure()) {
                            slot.circuitBreaker().onError(elapsed, TimeUnit.NANOSECONDS, ex);
                        } else {
                            // 400 / context_length / content_filter 属于客户端请求错误，不计入熔断器失败率
                            slot.circuitBreaker().releasePermission();
                        }
                    }
                    recordMetric(slot, resolvedOptions.tier(), ex.getErrorKind().metricTag(), fallbackUsed);
                    lastError = ex;

                    if (ex.isAfterFirstDelta()) {
                        log.warn("LLM target={} failed after first delta emitted, aborting without retry/failover",
                                slot.name());
                        throw ex;
                    }
                    if (!ex.isRetryableSameTarget()) {
                        if (!ex.isFailoverEligible()) {
                            throw ex;
                        }
                        log.warn("LLM target={} non-retryable failover error ({}), switching target",
                                slot.name(), ex.getErrorKind().metricTag());
                        break;
                    }
                    if (ex.getErrorKind() == LlmErrorKind.TIMEOUT && targetIdx + 1 < routeOrder.size()) {
                        log.warn("LLM target={} timed out, failing over immediately to next target with remaining budget",
                                slot.name());
                        break;
                    }
                    if (retry < maxRetries) {
                        long sleepMs = computeBackoffMs(ex, retry, res);
                        long remainingMs = TimeUnit.NANOSECONDS.toMillis(deadlineNanos - System.nanoTime());
                        if (remainingMs <= sleepMs + MIN_RETRY_REMAINING_MS) {
                            log.warn("LLM target={} insufficient remaining budget ({}ms) for retry sleep ({}ms)",
                                    slot.name(), remainingMs, sleepMs);
                            break;
                        }
                        if (sleepMs > 0) {
                            sleepQuietly(sleepMs);
                        }
                    }
                } finally {
                    slot.bulkhead().onComplete();
                }
            }
        }

        if (lastError != null) {
            throw lastError;
        }
        throw new LlmException(LlmException.NETWORK, "无可用的 LLM 通道");
    }

    public CircuitBreaker.State circuitState(String targetName) {
        TargetSlot slot = slots.get(targetName);
        return slot == null ? null : slot.circuitBreaker().getState();
    }

    public Map<String, String> circuitStates() {
        Map<String, String> out = new LinkedHashMap<>();
        for (TargetSlot slot : slots.values()) {
            out.put(slot.name(), slot.circuitBreaker().getState().name());
        }
        return out;
    }

    public List<String> configuredTargets() {
        return List.copyOf(slots.keySet());
    }

    public void resetBreakers() {
        for (TargetSlot slot : slots.values()) {
            slot.circuitBreaker().reset();
        }
    }

    List<TargetSlot> resolveRouteOrder(ModelTier tier) {
        List<TargetSlot> order = new ArrayList<>(3);
        if (tier == ModelTier.FAST) {
            addIfPresent(order, "fast");
            addIfPresent(order, "primary");
            addIfPresent(order, "fallback");
        } else {
            addIfPresent(order, "primary");
            addIfPresent(order, "fallback");
        }
        return order;
    }

    private void addIfPresent(List<TargetSlot> out, String name) {
        TargetSlot slot = slots.get(name);
        if (slot != null) {
            out.add(slot);
        }
    }

    private long computeBackoffMs(LlmException ex, int retryIndex, Resilience res) {
        if (ex.getRetryAfterMs() != null) {
            return Math.max(0L, Math.min(ex.getRetryAfterMs(), res.getMaxRetryAfterMs()));
        }
        long base = Math.max(0L, res.getBaseBackoffMs());
        long max = Math.max(base, res.getMaxBackoffMs());
        if (base == 0L) {
            return 0L;
        }
        long expCap = base;
        for (int i = 0; i < retryIndex; i++) {
            if (expCap >= max / 2) {
                expCap = max;
                break;
            }
            expCap *= 2;
        }
        expCap = Math.min(expCap, max);
        // Full Jitter: uniform random in [base/2, expCap] avoids thundering herd while keeping bounded progress
        long minDelay = Math.min(expCap, Math.max(1L, base / 2));
        return ThreadLocalRandom.current().nextLong(minDelay, expCap + 1);
    }

    private static void sleepQuietly(long sleepMs) {
        try {
            Thread.sleep(sleepMs);
        } catch (InterruptedException ex) {
            Thread.currentThread().interrupt();
            throw new LlmException(LlmException.TIMEOUT, "LLM 重试退避被中断");
        }
    }

    private void recordMetric(TargetSlot slot, ModelTier tier, String outcome, boolean fallbackUsed) {
        if (meterRegistry == null) {
            return;
        }
        meterRegistry.counter(
                "rag_llm_requests_total",
                "target", slot.name(),
                "model", slot.model() == null ? "unknown" : slot.model(),
                "tier", tier.wireValue(),
                "outcome", outcome,
                "fallback_used", String.valueOf(fallbackUsed)
        ).increment();
    }

    record TargetSlot(
            String name,
            String model,
            OpenAiCompatibleLlmClient client,
            CircuitBreaker circuitBreaker,
            Bulkhead bulkhead
    ) {
    }
}
