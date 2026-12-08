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
            Boolean sync
    ) {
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
            Integer topK
    ) {
    }

    public record RagAskResponse(
            String answer,
            List<Map<String, Object>> sources,
            boolean refused,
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
