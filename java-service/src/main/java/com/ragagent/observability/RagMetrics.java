package com.ragagent.observability;

import io.micrometer.core.instrument.Counter;
import io.micrometer.core.instrument.Gauge;
import io.micrometer.core.instrument.MeterRegistry;
import io.micrometer.core.instrument.Timer;
import java.time.Duration;
import java.util.concurrent.TimeUnit;
import java.util.function.Supplier;
import org.springframework.beans.factory.ObjectProvider;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Component;

/**
 * 业务级 Prometheus/Micrometer 指标统一注册中心（支持测试场景无 MeterRegistry 降级为 NOOP）。
 */
@Component
public class RagMetrics {

    private static final Duration[] STAGE_SLO_BUCKETS = new Duration[]{
            Duration.ofMillis(20),
            Duration.ofMillis(50),
            Duration.ofMillis(100),
            Duration.ofMillis(250),
            Duration.ofMillis(500),
            Duration.ofSeconds(1),
            Duration.ofMillis(2500),
            Duration.ofSeconds(5),
            Duration.ofSeconds(10),
            Duration.ofSeconds(30)
    };

    private final MeterRegistry registry;

    @Autowired
    public RagMetrics(ObjectProvider<MeterRegistry> registryProvider) {
        this(registryProvider == null ? null : registryProvider.getIfAvailable());
    }

    public RagMetrics(MeterRegistry registry) {
        this.registry = registry;
    }

    public void recordQaRequest(String path, String outcome, boolean stream) {
        if (registry == null) {
            return;
        }
        Counter.builder("rag_qa_requests_total")
                .description("Total QA requests by path, outcome, and streaming flag")
                .tag("path", safe(path))
                .tag("outcome", safe(outcome))
                .tag("stream", String.valueOf(stream))
                .register(registry)
                .increment();
    }

    public void recordStageDurationMs(String stage, String path, Long durationMs) {
        if (registry == null || durationMs == null || durationMs < 0) {
            return;
        }
        Timer.builder("rag_qa_stage_duration_seconds")
                .description("Duration of QA stages in seconds")
                .tag("stage", safe(stage))
                .tag("path", safe(path))
                .serviceLevelObjectives(STAGE_SLO_BUCKETS)
                .register(registry)
                .record(durationMs, TimeUnit.MILLISECONDS);
    }

    public void recordCacheResult(String result) {
        if (registry == null) {
            return;
        }
        Counter.builder("rag_qa_cache_total")
                .description("QA cache lookup outcomes")
                .tag("result", safe(result))
                .register(registry)
                .increment();
    }

    public void recordTokens(String path, String model, Integer promptTokens, Integer completionTokens) {
        if (registry == null) {
            return;
        }
        if (promptTokens != null && promptTokens > 0) {
            Counter.builder("rag_llm_tokens_total")
                    .description("Total LLM tokens consumed")
                    .tag("path", safe(path))
                    .tag("model", safe(model))
                    .tag("type", "prompt")
                    .register(registry)
                    .increment(promptTokens);
        }
        if (completionTokens != null && completionTokens > 0) {
            Counter.builder("rag_llm_tokens_total")
                    .description("Total LLM tokens consumed")
                    .tag("path", safe(path))
                    .tag("model", safe(model))
                    .tag("type", "completion")
                    .register(registry)
                    .increment(completionTokens);
        }
    }

    public void recordFeedback(String rating, String reasonCode) {
        if (registry == null) {
            return;
        }
        Counter.builder("rag_feedback_total")
                .description("User thumbs up/down feedback counts")
                .tag("rating", safe(rating))
                .tag("reason", safe(reasonCode))
                .register(registry)
                .increment();
    }

    public void recordOutboxEvent(String eventType, String outcome) {
        if (registry == null) {
            return;
        }
        Counter.builder("rag_outbox_events_total")
                .description("Transactional outbox event lifecycle counts")
                .tag("event_type", safe(eventType))
                .tag("outcome", safe(outcome))
                .register(registry)
                .increment();
    }

    public void registerOutboxGauges(Supplier<Number> pendingSupplier, Supplier<Number> deadSupplier) {
        if (registry == null) {
            return;
        }
        Gauge.builder("rag_outbox_pending_count", pendingSupplier)
                .description("Current number of pending outbox events")
                .register(registry);
        Gauge.builder("rag_outbox_dead_count", deadSupplier)
                .description("Current number of dead-letter outbox events")
                .register(registry);
    }

    public void recordGuardrail(String stage, String rule, String action) {
        if (registry == null) {
            return;
        }
        Counter.builder("rag_guardrail_events_total")
                .description("AI guardrail detections and actions")
                .tag("stage", safe(stage))
                .tag("rule", safe(rule))
                .tag("action", safe(action))
                .register(registry)
                .increment();
    }

    public void recordBudgetEvent(String action) {
        if (registry == null) {
            return;
        }
        Counter.builder("rag_budget_events_total")
                .description("Token budget warn/degrade/reject events")
                .tag("action", safe(action))
                .register(registry)
                .increment();
    }

    private static String safe(String v) {
        return (v == null || v.isBlank()) ? "none" : v;
    }
}
