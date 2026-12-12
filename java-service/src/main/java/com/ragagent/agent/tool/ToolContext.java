package com.ragagent.agent.tool;

import com.ragagent.dto.AgentDtos.PendingActionOut;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.function.Consumer;

/**
 * 一次 Agent 运行的上下文：当前用户、会话、知识库都由服务端在鉴权后填入，模型无法修改。
 * 工具只能通过它拿到"我是谁、我在哪个会话"，所以越权必须先突破 JWT。
 */
public class ToolContext {

    private final Long userId;
    private final Long conversationId;
    private final Long knowledgeBaseId;
    private final Long runId;
    private final Long currentUserMessageId;
    private final List<Map<String, Object>> sources = new ArrayList<>();
    private final List<PendingActionOut> pendingActions = new ArrayList<>();
    private Consumer<PendingActionOut> pendingActionListener = a -> { };

    public ToolContext(Long userId, Long conversationId, Long knowledgeBaseId, Long runId, Long currentUserMessageId) {
        this.userId = Objects.requireNonNull(userId, "userId");
        this.conversationId = conversationId;
        this.knowledgeBaseId = knowledgeBaseId;
        this.runId = runId;
        this.currentUserMessageId = currentUserMessageId;
    }

    public Long userId() {
        return userId;
    }

    public Long conversationId() {
        return conversationId;
    }

    public Long knowledgeBaseId() {
        return knowledgeBaseId;
    }

    public Long runId() {
        return runId;
    }

    public Long currentUserMessageId() {
        return currentUserMessageId;
    }

    /**
     * 登记一条检索引用并返回它在本次运行中的全局编号（从 1 开始，按 chunk_id 去重），
     * 保证多次检索时模型引用的 [n] 与最终落库的 sources 顺序一致。
     */
    public synchronized int addSource(Map<String, Object> source) {
        Object chunkId = source.get("chunk_id");
        if (chunkId != null) {
            for (int i = 0; i < sources.size(); i++) {
                if (chunkId.equals(sources.get(i).get("chunk_id"))) {
                    return i + 1;
                }
            }
        }
        sources.add(source);
        return sources.size();
    }

    public synchronized List<Map<String, Object>> sources() {
        return Collections.unmodifiableList(new ArrayList<>(sources));
    }

    public synchronized void addPendingAction(PendingActionOut action) {
        boolean exists = pendingActions.stream().anyMatch(a -> a.actionToken().equals(action.actionToken()));
        if (!exists) {
            pendingActions.add(action);
            pendingActionListener.accept(action);
        }
    }

    public synchronized List<PendingActionOut> pendingActions() {
        return Collections.unmodifiableList(new ArrayList<>(pendingActions));
    }

    public synchronized void onPendingAction(Consumer<PendingActionOut> listener) {
        this.pendingActionListener = listener == null ? a -> { } : listener;
    }
}
