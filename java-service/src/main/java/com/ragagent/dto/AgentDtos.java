package com.ragagent.dto;

import com.ragagent.entity.AgentPendingActionEntity;
import com.ragagent.entity.AgentRunEntity;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.Size;
import java.time.OffsetDateTime;
import java.util.List;
import java.util.Map;

public final class AgentDtos {

    private AgentDtos() {
    }

    public record AgentChatRequest(
            @NotNull(message = "conversation_id 不能为空")
            Long conversationId,
            @NotBlank(message = "message 不能为空")
            @Size(min = 1, max = 4000, message = "message 长度需在 1~4000 之间")
            String message
    ) {
    }

    public record UsageOut(Integer promptTokens, Integer completionTokens, Integer totalTokens) {
    }

    public record ToolCallOut(int step, String name, boolean ok, String errorCode, long latencyMs) {
    }

    public record PendingActionOut(
            String actionToken,
            String toolName,
            String resourceType,
            Long resourceId,
            String description,
            String status,
            OffsetDateTime expiresAt
    ) {
        public static PendingActionOut from(AgentPendingActionEntity e, String description) {
            return new PendingActionOut(e.getActionToken(), e.getToolName(), e.getResourceType(), e.getResourceId(),
                    description, e.getStatus(), e.getExpiresAt());
        }
    }

    public record AgentChatResponse(
            Long runId,
            String status,
            String answer,
            Long messageId,
            int steps,
            List<ToolCallOut> toolCalls,
            List<PendingActionOut> pendingActions,
            List<Map<String, Object>> sources,
            UsageOut usage,
            long latencyMs
    ) {
    }

    public record ActionResultOut(
            String actionToken,
            String status,
            boolean replayed,
            String message,
            Long documentId,
            String documentStatus
    ) {
    }

    public record AgentRunOut(
            Long id,
            Long conversationId,
            String status,
            String model,
            int steps,
            int llmCalls,
            List<Map<String, Object>> toolCalls,
            UsageOut usage,
            Long latencyMs,
            String errorCode,
            OffsetDateTime createdAt
    ) {
        public static AgentRunOut from(AgentRunEntity e) {
            return new AgentRunOut(e.getId(), e.getConversationId(), e.getStatus(), e.getModel(),
                    e.getSteps() == null ? 0 : e.getSteps(), e.getLlmCalls() == null ? 0 : e.getLlmCalls(),
                    e.getToolCalls() == null ? List.of() : e.getToolCalls(),
                    new UsageOut(e.getPromptTokens(), e.getCompletionTokens(), e.getTotalTokens()),
                    e.getLatencyMs(), e.getErrorCode(), e.getCreatedAt());
        }
    }
}
