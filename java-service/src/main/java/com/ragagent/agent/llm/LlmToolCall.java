package com.ragagent.agent.llm;

/** 模型请求的一次工具调用；arguments 为模型生成的原始 JSON 字符串（未校验）。 */
public record LlmToolCall(String id, String name, String arguments) {
}
