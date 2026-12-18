package com.ragagent.agent.tools;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ObjectNode;
import com.ragagent.agent.AgentActionService;
import com.ragagent.agent.tool.AgentTool;
import com.ragagent.agent.tool.ToolArgs;
import com.ragagent.agent.tool.ToolContext;
import com.ragagent.dto.AgentDtos.PendingActionOut;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;
import org.springframework.stereotype.Component;

/**
 * 写工具：重试失败文档的摄入。模型调用它只会生成"待确认操作"，真正执行要用户本人调用确认接口。
 * action_token 不回给模型（模型不需要也不应该接触确认凭据），只通过 API 响应 / SSE 事件下发给前端。
 */
@Component
public class RetryFailedDocumentTool implements AgentTool {

    public static final String NAME = AgentActionService.TOOL_RETRY_DOCUMENT;
    private static final Set<String> ARGS = Set.of("document_id", "reason");

    private final AgentActionService actionService;

    public RetryFailedDocumentTool(AgentActionService actionService) {
        this.actionService = actionService;
    }

    @Override
    public String name() {
        return NAME;
    }

    @Override
    public boolean isWrite() {
        return true;
    }

    @Override
    public String description() {
        return "为一篇处理失败（status=failed）的文档发起重新摄入。注意：调用后只会生成一条待用户确认的操作，"
                + "不会立即执行；你必须告诉用户需要在界面上确认，不能声称已经执行。";
    }

    @Override
    public ObjectNode parameters() {
        ObjectNode s = ToolArgs.schema();
        ToolArgs.prop(s, "document_id", "integer", "要重试的文档 ID（先用 list_my_knowledge_bases 查到）").put("minimum", 1);
        ToolArgs.prop(s, "reason", "string", "向用户说明为什么建议重试").put("maxLength", 200);
        ToolArgs.required(s, "document_id");
        return s;
    }

    @Override
    public Object execute(ToolContext ctx, JsonNode args) {
        ToolArgs.rejectUnknown(args, ARGS);
        Long documentId = ToolArgs.longValue(args, "document_id", true, 1, Long.MAX_VALUE);
        String reason = ToolArgs.string(args, "reason", false, 200);
        PendingActionOut action = actionService.proposeRetry(ctx, documentId, reason);
        ctx.addPendingAction(action);
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("status", "confirmation_required");
        out.put("document_id", documentId);
        out.put("description", action.description());
        out.put("expires_at", action.expiresAt() == null ? null : action.expiresAt().toString());
        out.put("message", "已生成待确认操作，需要用户在界面中点击确认后才会执行；你不能代替用户确认。");
        return out;
    }
}
