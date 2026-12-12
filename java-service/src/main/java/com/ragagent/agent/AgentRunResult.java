package com.ragagent.agent;

import com.ragagent.agent.llm.LlmUsage;
import java.util.List;

/**
 * 一次 Agent 运行的结果与可观测数据。
 *
 * @param fallback   answer 是否为服务端兜底文案（超时/失败/超步数），兜底文案不落库为 assistant 消息
 * @param llmCalls   成功返回的 LLM 调用次数
 * @param llmFailures 失败（超时/HTTP 错误等）的 LLM 调用次数
 */
public record AgentRunResult(
        String status,
        String answer,
        boolean fallback,
        int steps,
        int llmCalls,
        int llmFailures,
        List<ToolCallRecord> toolCalls,
        LlmUsage usage,
        long latencyMs,
        String errorCode
) {

    /** 单次工具调用记录（参数只保留截断后的预览，不含任何凭据）。 */
    public record ToolCallRecord(int step, String name, String arguments, boolean ok, String errorCode, long latencyMs) {
    }
}
