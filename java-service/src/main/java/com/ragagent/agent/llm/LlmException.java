package com.ragagent.agent.llm;

/**
 * LLM 调用失败。code 是可以安全写进运行记录/返回给前端的机器码，message 不包含响应体或密钥。
 */
public class LlmException extends RuntimeException {

    public static final String TIMEOUT = "llm_timeout";
    public static final String HTTP_ERROR = "llm_http_error";
    public static final String BAD_RESPONSE = "llm_bad_response";
    public static final String NETWORK = "llm_network_error";

    private final String code;

    public LlmException(String code, String message) {
        super(message);
        this.code = code;
    }

    public LlmException(String code, String message, Throwable cause) {
        super(message, cause);
        this.code = code;
    }

    public String getCode() {
        return code;
    }
}
