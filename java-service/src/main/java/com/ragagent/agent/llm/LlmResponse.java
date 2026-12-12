package com.ragagent.agent.llm;

import java.util.List;

/** 一次 Chat Completions 调用的结果。toolCalls 为空表示模型给出了最终回答。 */
public record LlmResponse(String content, List<LlmToolCall> toolCalls, String finishReason, LlmUsage usage) {

    public LlmResponse {
        toolCalls = toolCalls == null ? List.of() : List.copyOf(toolCalls);
    }

    public boolean hasToolCalls() {
        return !toolCalls.isEmpty();
    }
}
