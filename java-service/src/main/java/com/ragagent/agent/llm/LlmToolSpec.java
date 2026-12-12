package com.ragagent.agent.llm;

import com.fasterxml.jackson.databind.JsonNode;

/** 暴露给模型的工具定义：name + description + JSON Schema 参数。 */
public record LlmToolSpec(String name, String description, JsonNode parameters) {
}
