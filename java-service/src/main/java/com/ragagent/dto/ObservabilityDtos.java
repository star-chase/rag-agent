package com.ragagent.dto;

import com.ragagent.entity.MessageFeedbackEntity;
import com.ragagent.entity.QaTraceEntity;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.Pattern;
import jakarta.validation.constraints.Size;
import java.time.OffsetDateTime;
import java.util.List;
import java.util.Map;

public final class ObservabilityDtos {

    private ObservabilityDtos() {
    }

    public record FeedbackRequest(
            @NotBlank(message = "rating 不能为空")
            @Pattern(regexp = "^(up|down)$", message = "rating 仅支持 up 或 down")
            String rating,

            @Pattern(
                    regexp = "^(hallucination|irrelevant|missing_info|bad_citation|slow|other)?$",
                    message = "无效的 reason_code"
            )
            String reasonCode,

            @Size(max = 500, message = "comment 不能超过 500 字")
            String comment
    ) {
    }

    public record FeedbackOut(
            Long id,
            Long messageId,
            Long conversationId,
            String rating,
            String reasonCode,
            String comment,
            OffsetDateTime updatedAt
    ) {
        public static FeedbackOut from(MessageFeedbackEntity e) {
            if (e == null) {
                return null;
            }
            return new FeedbackOut(
                    e.getId(),
                    e.getMessageId(),
                    e.getConversationId(),
                    e.getRating(),
                    e.getReasonCode(),
                    e.getComment(),
                    e.getUpdatedAt()
            );
        }
    }

    public record QaTraceOut(
            Long id,
            String requestId,
            Long conversationId,
            Long messageId,
            Long knowledgeBaseId,
            Long agentRunId,
            String path,
            String question,
            String rewrittenQuery,
            List<Map<String, Object>> retrievedChunks,
            String answerPreview,
            String model,
            String modelTarget,
            boolean fallbackUsed,
            boolean cached,
            boolean refused,
            boolean rerankFallback,
            Integer promptTokens,
            Integer completionTokens,
            Integer totalTokens,
            Integer retrievalMs,
            Integer rerankMs,
            Integer ttftMs,
            Integer totalMs,
            List<Map<String, Object>> guardrailFlags,
            Boolean citationValid,
            String errorCode,
            FeedbackOut feedback,
            OffsetDateTime createdAt
    ) {
        public static QaTraceOut from(QaTraceEntity t, MessageFeedbackEntity fb) {
            return new QaTraceOut(
                    t.getId(),
                    t.getRequestId(),
                    t.getConversationId(),
                    t.getMessageId(),
                    t.getKnowledgeBaseId(),
                    t.getAgentRunId(),
                    t.getPath(),
                    t.getQuestion(),
                    t.getRewrittenQuery(),
                    t.getRetrievedChunks() != null ? t.getRetrievedChunks() : List.of(),
                    t.getAnswerPreview(),
                    t.getModel(),
                    t.getModelTarget(),
                    Boolean.TRUE.equals(t.getFallbackUsed()),
                    Boolean.TRUE.equals(t.getCached()),
                    Boolean.TRUE.equals(t.getRefused()),
                    Boolean.TRUE.equals(t.getRerankFallback()),
                    t.getPromptTokens(),
                    t.getCompletionTokens(),
                    t.getTotalTokens(),
                    t.getRetrievalMs(),
                    t.getRerankMs(),
                    t.getTtftMs(),
                    t.getTotalMs(),
                    t.getGuardrailFlags() != null ? t.getGuardrailFlags() : List.of(),
                    t.getCitationValid(),
                    t.getErrorCode(),
                    FeedbackOut.from(fb),
                    t.getCreatedAt()
            );
        }
    }

    public record BudgetSummaryOut(
            long usedTokens,
            long ragTokens,
            long agentTokens,
            long dailyLimit,
            double usageRatio,
            String status,
            String exceedAction,
            double estimatedCostCny
    ) {
    }
}
