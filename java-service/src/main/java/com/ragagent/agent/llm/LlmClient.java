package com.ragagent.agent.llm;

import java.time.Duration;
import java.util.List;
import java.util.function.Consumer;

/**
 * Agent 循环依赖的最小 LLM 抽象（便于单测 mock）。
 */
public interface LlmClient {

    /**
     * 调用一次 Chat Completions。
     *
     * @param messages 完整消息列表
     * @param tools    可用工具；为空时不下发 tools 字段
     * @param timeout  本次调用允许的最长耗时
     * @param onDelta  非 null 时以流式方式调用，并把文本增量逐段回调；null 时非流式调用
     */
    LlmResponse chat(List<LlmMessage> messages, List<LlmToolSpec> tools, Duration timeout, Consumer<String> onDelta);

    /** 运行记录里写的模型名。 */
    String modelName();
}
