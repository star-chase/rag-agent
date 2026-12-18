package com.ragagent.agent.tool;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

/**
 * Agent 工具：在 Java 进程内直接调用业务 Service，天然带着当前用户（ToolContext）的租户与权限。
 *
 * <p>实现约定：
 * <ul>
 *   <li>参数一律经 {@link ToolArgs} 校验，非法参数抛 {@link ToolArgumentException}（消息会回给模型）；</li>
 *   <li>业务拒绝抛 ApiException（其 detail 是面向用户的安全文案）；</li>
 *   <li>其它异常由 AgentRunner 统一吞掉并换成通用错误码，堆栈只进服务端日志。</li>
 * </ul>
 */
public interface AgentTool {

    String name();

    String description();

    /** JSON Schema（type=object）。 */
    ObjectNode parameters();

    /** 是否会改变业务数据。写工具只能"提议"，真正执行需要用户确认。 */
    default boolean isWrite() {
        return false;
    }

    /** 执行工具，返回可被 Jackson 序列化的结果（建议 Map / List）。 */
    Object execute(ToolContext ctx, JsonNode args);
}
