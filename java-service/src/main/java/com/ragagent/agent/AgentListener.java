package com.ragagent.agent;

/** Agent 运行过程事件回调（SSE 用它把进度推给前端；非流式用空实现）。 */
public interface AgentListener {

    AgentListener NOOP = new AgentListener() { };

    default void onStep(int step) {
    }

    default void onToolCall(int step, String toolName, String argumentsPreview) {
    }

    default void onToolResult(int step, String toolName, boolean ok, String errorCode, long latencyMs) {
    }

    /** 文本增量。约定：最终回答 = 最后一次 tool_result 之后收到的全部 delta。 */
    default void onDelta(String text) {
    }

    /** 返回 true 表示流式输出（LLM 以 stream=true 调用）。 */
    default boolean streaming() {
        return false;
    }
}
