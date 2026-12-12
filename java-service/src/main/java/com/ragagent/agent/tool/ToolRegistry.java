package com.ragagent.agent.tool;

import com.ragagent.agent.llm.LlmToolSpec;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.springframework.stereotype.Component;

/** 收集所有 AgentTool Bean，按名字索引并生成下发给模型的工具定义。 */
@Component
public class ToolRegistry {

    private final Map<String, AgentTool> tools = new LinkedHashMap<>();

    public ToolRegistry(List<AgentTool> tools) {
        for (AgentTool tool : tools) {
            if (this.tools.putIfAbsent(tool.name(), tool) != null) {
                throw new IllegalStateException("重复的 Agent 工具名: " + tool.name());
            }
        }
    }

    public Optional<AgentTool> find(String name) {
        return Optional.ofNullable(name == null ? null : tools.get(name));
    }

    public List<LlmToolSpec> specs() {
        return tools.values().stream()
                .map(t -> new LlmToolSpec(t.name(), t.description(), t.parameters()))
                .toList();
    }

    public List<String> names() {
        return List.copyOf(tools.keySet());
    }
}
