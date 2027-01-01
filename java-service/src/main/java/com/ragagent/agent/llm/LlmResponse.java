package com.ragagent.agent.llm;

import java.util.List;

/** 一次 Chat Completions 调用的结果。toolCalls 为空表示模型给出了最终回答。 */
public record LlmResponse(
        String content,
        List<LlmToolCall> toolCalls,
        String finishReason,
        LlmUsage usage,
        String modelUsed,
        String targetName,
        boolean fallbackUsed,
        int attempts
) {

    public LlmResponse {
        toolCalls = toolCalls == null ? List.of() : List.copyOf(toolCalls);
        attempts = Math.max(1, attempts);
    }

    public LlmResponse(String content, List<LlmToolCall> toolCalls, String finishReason, LlmUsage usage) {
        this(content, toolCalls, finishReason, usage, null, null, false, 1);
    }

    public LlmResponse withRoutingMeta(String modelUsed, String targetName, boolean fallbackUsed, int attempts) {
        return new LlmResponse(
                this.content,
                this.toolCalls,
                this.finishReason,
                this.usage,
                modelUsed,
                targetName,
                fallbackUsed,
                attempts
        );
    }

    public boolean hasToolCalls() {
        return !toolCalls.isEmpty();
    }
}
