package com.ragagent.config;

import jakarta.validation.constraints.Min;
import org.springframework.boot.context.properties.ConfigurationProperties;
import org.springframework.validation.annotation.Validated;

/**
 * Java 原生 Agent 层配置（rag.agent.*）。
 *
 * <p>LLM 走 OpenAI 兼容的 Chat Completions + function calling 协议（默认 DeepSeek）。
 * api-key 只从环境变量注入（AGENT_LLM_API_KEY，回落到 DEEPSEEK_API_KEY），不写入任何配置文件或日志。
 */
@Validated
@ConfigurationProperties(prefix = "rag.agent")
public class AgentProperties {

    /** 总开关；关闭或未配置 api-key 时 /agent/** 返回 503。 */
    private boolean enabled = true;
    private String baseUrl = "https://api.deepseek.com/v1";
    private String apiKey = "";
    private String model = "deepseek-flash";
    private double temperature = 0.2;
    /** 一次运行最多调用 LLM 的次数（= 决策步数），至少 2（1 步调用工具 + 1 步汇总回答）。 */
    @Min(value = 2, message = "rag.agent.max-steps 至少为 2")
    private int maxSteps = 6;
    /** 一次运行最多执行的工具调用次数（并行工具调用也逐个计数）。 */
    @Min(1)
    private int maxToolCalls = 8;
    /** 一次运行的总超时（秒），包含所有 LLM 调用与工具执行。 */
    @Min(1)
    private int runTimeoutSeconds = 90;
    /** 单次 LLM 调用超时（秒），实际取 min(本值, 剩余运行时间)。 */
    @Min(1)
    private int llmTimeoutSeconds = 45;
    /** 单次工具执行超时（秒）。 */
    @Min(1)
    private int toolTimeoutSeconds = 30;
    /** 回填给 LLM 的单条工具结果最大字符数。 */
    @Min(200)
    private int maxToolResultChars = 6000;
    /** 带入 prompt 的最近会话消息条数。 */
    @Min(0)
    private int historyMessages = 6;
    /** Agent 提议的写操作等待用户确认的有效期（分钟）。 */
    @Min(1)
    private int pendingActionTtlMinutes = 10;
    /** 每用户每日 token 上限（按 agent_runs.total_tokens 累计），<=0 表示不限制。 */
    private long dailyTokenLimit = 0;
    @Min(1)
    private int connectTimeoutSeconds = 10;

    /** 备选 LLM 通道（主通道熔断/故障时自动 Failover，支持跨供应商 OpenAI 兼容 API）。 */
    private ModelEndpoint fallback = new ModelEndpoint();
    /** 轻量/低成本 LLM 通道（预算降级或快通道优先使用；未配置时自动回落主通道）。 */
    private ModelEndpoint fast = new ModelEndpoint();
    /** 熔断、舱壁与退避重试配置。 */
    private Resilience resilience = new Resilience();

    public boolean isConfigured() {
        return enabled && ((apiKey != null && !apiKey.isBlank()) || fallback.isConfigured() || fast.isConfigured());
    }

    public boolean isEnabled() {
        return enabled;
    }

    public void setEnabled(boolean enabled) {
        this.enabled = enabled;
    }

    public String getBaseUrl() {
        return baseUrl;
    }

    public void setBaseUrl(String baseUrl) {
        this.baseUrl = baseUrl;
    }

    public String getApiKey() {
        return apiKey;
    }

    public void setApiKey(String apiKey) {
        this.apiKey = apiKey;
    }

    public String getModel() {
        return model;
    }

    public void setModel(String model) {
        this.model = model;
    }

    public double getTemperature() {
        return temperature;
    }

    public void setTemperature(double temperature) {
        this.temperature = temperature;
    }

    public int getMaxSteps() {
        return maxSteps;
    }

    public void setMaxSteps(int maxSteps) {
        this.maxSteps = maxSteps;
    }

    public int getMaxToolCalls() {
        return maxToolCalls;
    }

    public void setMaxToolCalls(int maxToolCalls) {
        this.maxToolCalls = maxToolCalls;
    }

    public int getRunTimeoutSeconds() {
        return runTimeoutSeconds;
    }

    public void setRunTimeoutSeconds(int runTimeoutSeconds) {
        this.runTimeoutSeconds = runTimeoutSeconds;
    }

    public int getLlmTimeoutSeconds() {
        return llmTimeoutSeconds;
    }

    public void setLlmTimeoutSeconds(int llmTimeoutSeconds) {
        this.llmTimeoutSeconds = llmTimeoutSeconds;
    }

    public int getToolTimeoutSeconds() {
        return toolTimeoutSeconds;
    }

    public void setToolTimeoutSeconds(int toolTimeoutSeconds) {
        this.toolTimeoutSeconds = toolTimeoutSeconds;
    }

    public int getMaxToolResultChars() {
        return maxToolResultChars;
    }

    public void setMaxToolResultChars(int maxToolResultChars) {
        this.maxToolResultChars = maxToolResultChars;
    }

    public int getHistoryMessages() {
        return historyMessages;
    }

    public void setHistoryMessages(int historyMessages) {
        this.historyMessages = historyMessages;
    }

    public int getPendingActionTtlMinutes() {
        return pendingActionTtlMinutes;
    }

    public void setPendingActionTtlMinutes(int pendingActionTtlMinutes) {
        this.pendingActionTtlMinutes = pendingActionTtlMinutes;
    }

    public int getConnectTimeoutSeconds() {
        return connectTimeoutSeconds;
    }

    public void setConnectTimeoutSeconds(int connectTimeoutSeconds) {
        this.connectTimeoutSeconds = connectTimeoutSeconds;
    }

    public long getDailyTokenLimit() {
        return dailyTokenLimit;
    }

    public void setDailyTokenLimit(long dailyTokenLimit) {
        this.dailyTokenLimit = dailyTokenLimit;
    }

    public ModelEndpoint getFallback() {
        return fallback;
    }

    public void setFallback(ModelEndpoint fallback) {
        this.fallback = fallback;
    }

    public ModelEndpoint getFast() {
        return fast;
    }

    public void setFast(ModelEndpoint fast) {
        this.fast = fast;
    }

    public Resilience getResilience() {
        return resilience;
    }

    public void setResilience(Resilience resilience) {
        this.resilience = resilience;
    }

    public static class ModelEndpoint {
        private boolean enabled = true;
        private String baseUrl = "";
        private String apiKey = "";
        private String model = "";
        private Double temperature;

        public boolean isConfigured() {
            return enabled
                    && baseUrl != null && !baseUrl.isBlank()
                    && apiKey != null && !apiKey.isBlank()
                    && model != null && !model.isBlank();
        }

        public boolean isEnabled() {
            return enabled;
        }

        public void setEnabled(boolean enabled) {
            this.enabled = enabled;
        }

        public String getBaseUrl() {
            return baseUrl;
        }

        public void setBaseUrl(String baseUrl) {
            this.baseUrl = baseUrl;
        }

        public String getApiKey() {
            return apiKey;
        }

        public void setApiKey(String apiKey) {
            this.apiKey = apiKey;
        }

        public String getModel() {
            return model;
        }

        public void setModel(String model) {
            this.model = model;
        }

        public Double getTemperature() {
            return temperature;
        }

        public void setTemperature(Double temperature) {
            this.temperature = temperature;
        }
    }

    public static class Resilience {
        @Min(0)
        private int maxRetriesPerTarget = 1;
        @Min(0)
        private long baseBackoffMs = 250;
        @Min(0)
        private long maxBackoffMs = 3000;
        @Min(0)
        private long maxRetryAfterMs = 10000;
        @Min(2)
        private int cbSlidingWindowSize = 10;
        @Min(1)
        private int cbMinimumCalls = 5;
        private float cbFailureRateThreshold = 50.0f;
        private float cbSlowCallRateThreshold = 80.0f;
        @Min(100)
        private long cbSlowCallDurationMs = 45000;
        @Min(1)
        private long cbWaitOpenSeconds = 30;
        @Min(1)
        private int cbHalfOpenCalls = 3;
        @Min(1)
        private int bulkheadMaxConcurrent = 32;
        @Min(0)
        private long bulkheadMaxWaitMs = 500;

        public int getMaxRetriesPerTarget() {
            return maxRetriesPerTarget;
        }

        public void setMaxRetriesPerTarget(int maxRetriesPerTarget) {
            this.maxRetriesPerTarget = maxRetriesPerTarget;
        }

        public long getBaseBackoffMs() {
            return baseBackoffMs;
        }

        public void setBaseBackoffMs(long baseBackoffMs) {
            this.baseBackoffMs = baseBackoffMs;
        }

        public long getMaxBackoffMs() {
            return maxBackoffMs;
        }

        public void setMaxBackoffMs(long maxBackoffMs) {
            this.maxBackoffMs = maxBackoffMs;
        }

        public long getMaxRetryAfterMs() {
            return maxRetryAfterMs;
        }

        public void setMaxRetryAfterMs(long maxRetryAfterMs) {
            this.maxRetryAfterMs = maxRetryAfterMs;
        }

        public int getCbSlidingWindowSize() {
            return cbSlidingWindowSize;
        }

        public void setCbSlidingWindowSize(int cbSlidingWindowSize) {
            this.cbSlidingWindowSize = cbSlidingWindowSize;
        }

        public int getCbMinimumCalls() {
            return cbMinimumCalls;
        }

        public void setCbMinimumCalls(int cbMinimumCalls) {
            this.cbMinimumCalls = cbMinimumCalls;
        }

        public float getCbFailureRateThreshold() {
            return cbFailureRateThreshold;
        }

        public void setCbFailureRateThreshold(float cbFailureRateThreshold) {
            this.cbFailureRateThreshold = cbFailureRateThreshold;
        }

        public float getCbSlowCallRateThreshold() {
            return cbSlowCallRateThreshold;
        }

        public void setCbSlowCallRateThreshold(float cbSlowCallRateThreshold) {
            this.cbSlowCallRateThreshold = cbSlowCallRateThreshold;
        }

        public long getCbSlowCallDurationMs() {
            return cbSlowCallDurationMs;
        }

        public void setCbSlowCallDurationMs(long cbSlowCallDurationMs) {
            this.cbSlowCallDurationMs = cbSlowCallDurationMs;
        }

        public long getCbWaitOpenSeconds() {
            return cbWaitOpenSeconds;
        }

        public void setCbWaitOpenSeconds(long cbWaitOpenSeconds) {
            this.cbWaitOpenSeconds = cbWaitOpenSeconds;
        }

        public int getCbHalfOpenCalls() {
            return cbHalfOpenCalls;
        }

        public void setCbHalfOpenCalls(int cbHalfOpenCalls) {
            this.cbHalfOpenCalls = cbHalfOpenCalls;
        }

        public int getBulkheadMaxConcurrent() {
            return bulkheadMaxConcurrent;
        }

        public void setBulkheadMaxConcurrent(int bulkheadMaxConcurrent) {
            this.bulkheadMaxConcurrent = bulkheadMaxConcurrent;
        }

        public long getBulkheadMaxWaitMs() {
            return bulkheadMaxWaitMs;
        }

        public void setBulkheadMaxWaitMs(long bulkheadMaxWaitMs) {
            this.bulkheadMaxWaitMs = bulkheadMaxWaitMs;
        }
    }
}
