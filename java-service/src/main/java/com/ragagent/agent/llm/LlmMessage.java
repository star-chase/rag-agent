package com.ragagent.agent.llm;

import java.util.List;

/**
 * OpenAI 兼容协议中的一条消息。role ∈ system / user / assistant / tool。
 * assistant 消息可携带 toolCalls；tool 消息必须携带 toolCallId。
 */
public record LlmMessage(String role, String content, List<LlmToolCall> toolCalls, String toolCallId) {

    public static LlmMessage system(String content) {
        return new LlmMessage("system", content, List.of(), null);
    }

    public static LlmMessage user(String content) {
        return new LlmMessage("user", content, List.of(), null);
    }

    public static LlmMessage assistant(String content) {
        return new LlmMessage("assistant", content, List.of(), null);
    }

    public static LlmMessage assistantToolCalls(String content, List<LlmToolCall> toolCalls) {
        return new LlmMessage("assistant", content, List.copyOf(toolCalls), null);
    }

    public static LlmMessage tool(String toolCallId, String content) {
        return new LlmMessage("tool", content, List.of(), toolCallId);
    }
}
