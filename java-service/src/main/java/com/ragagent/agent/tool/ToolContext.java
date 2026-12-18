package com.ragagent.agent.tool;

import com.ragagent.dto.AgentDtos.PendingActionOut;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.CancellationException;
import java.util.function.BooleanSupplier;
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
     * 登记一条检索引用并返回它在本次运行中的全局编号（从 1 开始，按 chunk_id 字符串化去重，
     * 避免 Jackson 反序列化的 Integer 与 Long 错配导致重复编号）。
     */
    public synchronized int addSource(Map<String, Object> source) {
        Object chunkId = source.get("chunk_id");
        if (chunkId != null) {
            String key = String.valueOf(chunkId);
            for (int i = 0; i < sources.size(); i++) {
                Object existing = sources.get(i).get("chunk_id");
                if (existing != null && key.equals(String.valueOf(existing))) {
                    return i + 1;
                }
            }
        }
        sources.add(source);
        return sources.size();
    }

    public synchronized int sourceCount() {
        return sources.size();
    }

    /** 回滚一次已超时/取消的读工具在中止瞬间追加的引用，保证落库 sources 与模型看到的工具结果一致。 */
    public synchronized void rollbackSourcesTo(int size) {
        while (sources.size() > size) {
            sources.remove(sources.size() - 1);
        }
    }

    /**
     * 构造受活跃标志保护的上下文视图供异步读工具使用：工具超时后标记 inactive，
     * 即使后台线程迟到执行到 addSource 也会被拒绝，绝不污染最终 sources。
     */
    public ToolContext guarded(BooleanSupplier active) {
        ToolContext parent = this;
        return new ToolContext(userId, conversationId, knowledgeBaseId, runId, currentUserMessageId) {
            @Override
            public int addSource(Map<String, Object> source) {
                synchronized (parent) {
                    if (!active.getAsBoolean() || Thread.currentThread().isInterrupted()) {
                        throw new CancellationException("tool_timed_out");
                    }
                    return parent.addSource(source);
                }
            }

            @Override
            public int sourceCount() {
                return parent.sourceCount();
            }

            @Override
            public void rollbackSourcesTo(int size) {
                parent.rollbackSourcesTo(size);
            }

            @Override
            public List<Map<String, Object>> sources() {
                return parent.sources();
            }

            @Override
            public void addPendingAction(PendingActionOut action) {
                synchronized (parent) {
                    if (!active.getAsBoolean() || Thread.currentThread().isInterrupted()) {
                        throw new CancellationException("tool_timed_out");
                    }
                    parent.addPendingAction(action);
                }
            }

            @Override
            public List<PendingActionOut> pendingActions() {
                return parent.pendingActions();
            }

            @Override
            public void onPendingAction(Consumer<PendingActionOut> listener) {
                parent.onPendingAction(listener);
            }
        };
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
