package com.ragagent.agent.llm;

/**
 * 细粒度 LLM 失败分类，用于统一决策：
 * 1) 是否在当前节点做退避重试；
 * 2) 是否计入当前节点的熔断器失败率；
 * 3) 是否允许向备选节点做故障转移（Failover）。
 */
public enum LlmErrorKind {

    RATE_LIMITED("rate_limited", true, true, true),
    UPSTREAM_5XX("upstream_5xx", true, true, true),
    TIMEOUT("timeout", true, true, true),
    NETWORK("network", true, true, true),
    AUTH_ERROR("auth_error", false, true, true),
    BAD_REQUEST("bad_request", false, false, false),
    CONTEXT_LENGTH_EXCEEDED("context_length", false, false, false),
    CONTENT_FILTER("content_filter", false, false, false),
    BAD_RESPONSE("bad_response", false, false, false),
    CIRCUIT_OPEN("circuit_open", false, false, true),
    BULKHEAD_FULL("bulkhead_full", false, false, true);

    private final String metricTag;
    private final boolean retryableSameTarget;
    private final boolean countsAsBreakerFailure;
    private final boolean failoverEligible;

    LlmErrorKind(
            String metricTag,
            boolean retryableSameTarget,
            boolean countsAsBreakerFailure,
            boolean failoverEligible
    ) {
        this.metricTag = metricTag;
        this.retryableSameTarget = retryableSameTarget;
        this.countsAsBreakerFailure = countsAsBreakerFailure;
        this.failoverEligible = failoverEligible;
    }

    public String metricTag() {
        return metricTag;
    }

    public boolean isRetryableSameTarget() {
        return retryableSameTarget;
    }

    public boolean countsAsBreakerFailure() {
        return countsAsBreakerFailure;
    }

    public boolean isFailoverEligible() {
        return failoverEligible;
    }
}
