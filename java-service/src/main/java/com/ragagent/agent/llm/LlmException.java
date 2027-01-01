package com.ragagent.agent.llm;

/**
 * LLM 调用失败。code 是可以安全写进运行记录/返回给前端的机器码，message 不包含响应体或密钥。
 */
public class LlmException extends RuntimeException {

    public static final String TIMEOUT = "llm_timeout";
    public static final String HTTP_ERROR = "llm_http_error";
    public static final String BAD_RESPONSE = "llm_bad_response";
    public static final String NETWORK = "llm_network_error";
    public static final String CIRCUIT_OPEN = "llm_circuit_open";
    public static final String BULKHEAD_FULL = "llm_bulkhead_full";

    private final String code;
    private final LlmErrorKind errorKind;
    private final Integer httpStatus;
    private final Long retryAfterMs;
    private final boolean afterFirstDelta;

    public LlmException(String code, String message) {
        this(code, message, null, inferKind(code), null, null, false);
    }

    public LlmException(String code, String message, Throwable cause) {
        this(code, message, cause, inferKind(code), null, null, false);
    }

    public LlmException(
            String code,
            String message,
            Throwable cause,
            LlmErrorKind errorKind,
            Integer httpStatus,
            Long retryAfterMs,
            boolean afterFirstDelta
    ) {
        super(message, cause);
        this.code = code;
        this.errorKind = errorKind != null ? errorKind : inferKind(code);
        this.httpStatus = httpStatus;
        this.retryAfterMs = retryAfterMs;
        this.afterFirstDelta = afterFirstDelta;
    }

    public static LlmException httpError(
            int status,
            LlmErrorKind kind,
            Long retryAfterMs
    ) {
        return new LlmException(
                HTTP_ERROR,
                "LLM 服务返回 HTTP " + status,
                null,
                kind,
                status,
                retryAfterMs,
                false
        );
    }

    public LlmException withAfterFirstDelta() {
        if (this.afterFirstDelta) {
            return this;
        }
        return new LlmException(
                this.code,
                this.getMessage(),
                this.getCause(),
                this.errorKind,
                this.httpStatus,
                this.retryAfterMs,
                true
        );
    }

    public String getCode() {
        return code;
    }

    public LlmErrorKind getErrorKind() {
        return errorKind;
    }

    public Integer getHttpStatus() {
        return httpStatus;
    }

    public Long getRetryAfterMs() {
        return retryAfterMs;
    }

    public boolean isAfterFirstDelta() {
        return afterFirstDelta;
    }

    public boolean isRetryableSameTarget() {
        return !afterFirstDelta && errorKind.isRetryableSameTarget();
    }

    public boolean isFailoverEligible() {
        return !afterFirstDelta && errorKind.isFailoverEligible();
    }

    public boolean countsAsBreakerFailure() {
        return errorKind.countsAsBreakerFailure();
    }

    private static LlmErrorKind inferKind(String code) {
        if (TIMEOUT.equals(code)) {
            return LlmErrorKind.TIMEOUT;
        }
        if (NETWORK.equals(code)) {
            return LlmErrorKind.NETWORK;
        }
        if (BAD_RESPONSE.equals(code)) {
            return LlmErrorKind.BAD_RESPONSE;
        }
        if (CIRCUIT_OPEN.equals(code)) {
            return LlmErrorKind.CIRCUIT_OPEN;
        }
        if (BULKHEAD_FULL.equals(code)) {
            return LlmErrorKind.BULKHEAD_FULL;
        }
        return LlmErrorKind.UPSTREAM_5XX;
    }
}
