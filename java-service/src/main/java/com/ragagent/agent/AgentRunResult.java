package com.ragagent.agent;

import com.ragagent.agent.llm.LlmUsage;
import java.util.List;

/** 一次 Agent 运行的结果与可观测数据。 */
public record AgentRunResult(
        String status,
        String answer,
        int steps,
        int llmCalls,
        List<ToolCallRecord> toolCalls,
        LlmUsage usage,
        long latencyMs,
        String errorCode
) {

    /** 单次工具调用记录（参数只保留截断后的预览，不含任何凭据）。 */
    public record ToolCallRecord(int step, String name, String arguments, boolean ok, String errorCode, long latencyMs) {
    }
}
