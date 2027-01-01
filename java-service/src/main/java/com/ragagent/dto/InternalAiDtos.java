package com.ragagent.dto;

import java.util.List;
import java.util.Map;

public final class InternalAiDtos {

    private InternalAiDtos() {
    }

    public record HistoryTurn(
            String role,
            String content
    ) {
    }

    public record IngestRequest(
            Long userId,
            Boolean sync,
            String eventKey
    ) {
        public IngestRequest(Long userId, Boolean sync) {
            this(userId, sync, null);
        }
    }

    public record IngestResponse(
            Long documentId,
            String mode,
            String status,
            String taskId,
            Integer chunkCount,
            String errorMessage
    ) {
    }

    public record ContextualizeRequest(
            String question,
            List<HistoryTurn> history
    ) {
    }

    public record ContextualizeResponse(
            boolean contextDependent,
            String standaloneQuery
    ) {
    }

    public record RagAskRequest(
            Long kbId,
            Long userId,
            String question,
            String retrievalQuery,
            List<HistoryTurn> history,
            Integer topK,
            String modelTier
    ) {
        public RagAskRequest(
                Long kbId,
                Long userId,
                String question,
                String retrievalQuery,
                List<HistoryTurn> history,
                Integer topK
        ) {
            this(kbId, userId, question, retrievalQuery, history, topK, null);
        }
    }

    public record TokenUsageMeta(
            Integer promptTokens,
            Integer completionTokens,
            Integer totalTokens
    ) {
    }

    public record StageTimingsMs(
            Integer retrievalMs,
            Integer rerankMs,
            Integer ttftMs,
            Integer llmMs,
            Integer totalMs
    ) {
    }

    public record RagAskResponse(
            String answer,
            List<Map<String, Object>> sources,
            boolean refused,
            boolean rewriteApplied,
            String rewrittenQuery,
            String model,
            String modelTarget,
            boolean fallbackUsed,
            boolean rerankFallback,
            TokenUsageMeta usage,
            StageTimingsMs timingsMs
    ) {
        public RagAskResponse(
                String answer,
                List<Map<String, Object>> sources,
                boolean refused,
                boolean rewriteApplied,
                String rewrittenQuery
        ) {
            this(answer, sources, refused, rewriteApplied, rewrittenQuery,
                    null, null, false, false, null, null);
        }
    }

    /** 纯检索请求（不调 LLM），供 Agent 的 search_knowledge_base 工具使用。 */
    public record RagSearchRequest(
            Long kbId,
            Long userId,
            String query,
            Integer topK,
            Integer maxCharsPerChunk
    ) {
    }

    public record RagSearchChunk(
            Integer index,
            Long chunkId,
            Long documentId,
            String filename,
            String content,
            Double score
    ) {
    }

    public record RagSearchResponse(
            List<RagSearchChunk> chunks,
            List<Map<String, Object>> sources,
            boolean rewriteApplied,
            String rewrittenQuery
    ) {
    }

    public record InternalHealthResponse(
            String status,
            Map<String, String> checks,
            Map<String, Object> aiConfig
    ) {
    }
}
