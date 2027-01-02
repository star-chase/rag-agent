package com.ragagent.agent.tools;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ObjectNode;
import com.ragagent.agent.tool.AgentTool;
import com.ragagent.agent.tool.ToolArgs;
import com.ragagent.agent.tool.ToolContext;
import com.ragagent.common.ApiException;
import com.ragagent.entity.MessageEntity;
import com.ragagent.governance.GuardrailService;
import com.ragagent.mapper.MessageMapper;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import org.springframework.beans.factory.ObjectProvider;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Component;

/**
 * 只读：查询"本会话"的历史消息（供模型总结或回答"我刚才问了什么"）。
 * 会话 ID 来自服务端鉴权后的 ToolContext，模型无法指定其它会话。
 */
@Component
public class ConversationHistoryTool implements AgentTool {

    public static final String NAME = "get_conversation_history";
    private static final Set<String> ARGS = Set.of("limit", "keyword", "role");
    private static final Set<String> ROLES = Set.of("user", "assistant");
    private static final int DEFAULT_LIMIT = 20;
    private static final int MAX_CONTENT_CHARS = 500;

    private final MessageMapper messageMapper;
    private final GuardrailService guardrailService;

    public ConversationHistoryTool(MessageMapper messageMapper) {
        this.messageMapper = messageMapper;
        this.guardrailService = null;
    }

    @Autowired
    public ConversationHistoryTool(
            MessageMapper messageMapper,
            ObjectProvider<GuardrailService> guardrailServiceProvider
    ) {
        this.messageMapper = messageMapper;
        this.guardrailService = guardrailServiceProvider == null ? null : guardrailServiceProvider.getIfAvailable();
    }

    @Override
    public String name() {
        return NAME;
    }

    @Override
    public String description() {
        return "读取当前会话之前的消息（按时间正序），可按关键词或角色过滤。用于总结本次对话、回顾用户之前问过的问题。";
    }

    @Override
    public ObjectNode parameters() {
        ObjectNode s = ToolArgs.schema();
        ToolArgs.prop(s, "limit", "integer", "最多返回多少条最近消息，默认 20").put("minimum", 1).put("maximum", 50);
        ToolArgs.prop(s, "keyword", "string", "只返回包含该关键词的消息").put("maxLength", 100);
        ObjectNode role = ToolArgs.prop(s, "role", "string", "只看用户或助手的消息");
        role.putArray("enum").add("user").add("assistant");
        return s;
    }

    @Override
    public Object execute(ToolContext ctx, JsonNode args) {
        ToolArgs.rejectUnknown(args, ARGS);
        Long limit = ToolArgs.longValue(args, "limit", false, 1, 50);
        String keyword = ToolArgs.string(args, "keyword", false, 100);
        String role = ToolArgs.enumValue(args, "role", ROLES);
        if (ctx.conversationId() == null) {
            throw ApiException.badRequest("当前没有会话上下文");
        }
        int n = limit == null ? DEFAULT_LIMIT : limit.intValue();
        LambdaQueryWrapper<MessageEntity> q = new LambdaQueryWrapper<MessageEntity>()
                .select(MessageEntity::getId, MessageEntity::getRole, MessageEntity::getContent, MessageEntity::getCreatedAt)
                .eq(MessageEntity::getConversationId, ctx.conversationId())
                .lt(ctx.currentUserMessageId() != null, MessageEntity::getId, ctx.currentUserMessageId())
                .eq(role != null, MessageEntity::getRole, role)
                .apply(keyword != null, "LOWER(content) LIKE {0} ESCAPE '\\'",
                        keyword == null ? null : "%" + escapeLike(keyword.toLowerCase(Locale.ROOT)) + "%")
                .orderByDesc(MessageEntity::getId)
                // n 已校验为 1~50 的整数，拼接安全
                .last("LIMIT " + n);
        List<MessageEntity> rows = new ArrayList<>(messageMapper.selectList(q));
        Collections.reverse(rows);
        List<Map<String, Object>> messages = new ArrayList<>();
        for (MessageEntity m : rows) {
            Map<String, Object> v = new LinkedHashMap<>();
            v.put("id", m.getId());
            v.put("role", m.getRole());
            String safeContent = guardrailService != null
                    ? guardrailService.redactForEgress(m.getContent())
                    : m.getContent();
            v.put("content", ToolArgs.truncate(safeContent, MAX_CONTENT_CHARS));
            v.put("created_at", m.getCreatedAt() == null ? null : m.getCreatedAt().toString());
            messages.add(v);
        }
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("conversation_id", ctx.conversationId());
        out.put("returned", messages.size());
        out.put("messages", messages);
        return out;
    }

    static String escapeLike(String raw) {
        return raw.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_");
    }
}
