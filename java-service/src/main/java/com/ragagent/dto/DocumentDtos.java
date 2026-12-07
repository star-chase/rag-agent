package com.ragagent.dto;

import com.ragagent.entity.ChunkViewEntity;
import com.ragagent.entity.DocumentEntity;
import java.time.OffsetDateTime;

public final class DocumentDtos {

    private DocumentDtos() {
    }

    public record DocumentOut(
            Long id,
            Long knowledgeBaseId,
            String filename,
            String fileType,
            Integer fileSize,
            String status,
            String errorMessage,
            Integer chunkCount,
            OffsetDateTime createdAt,
            OffsetDateTime updatedAt
    ) {
        public static DocumentOut from(DocumentEntity entity) {
            return new DocumentOut(
                    entity.getId(),
                    entity.getKnowledgeBaseId(),
                    entity.getFilename(),
                    entity.getFileType(),
                    entity.getFileSize(),
                    entity.getStatus(),
                    entity.getErrorMessage(),
                    entity.getChunkCount(),
                    entity.getCreatedAt(),
                    entity.getUpdatedAt()
            );
        }
    }

    public record DocumentStatusOut(
            Long id,
            String status,
            String errorMessage,
            Integer chunkCount
    ) {
        public static DocumentStatusOut from(DocumentEntity entity) {
            return new DocumentStatusOut(
                    entity.getId(),
                    entity.getStatus(),
                    entity.getErrorMessage(),
                    entity.getChunkCount()
            );
        }
    }

    public record ChunkOut(
            Long id,
            Integer seq,
            String content,
            Long parentId
    ) {
        public static ChunkOut from(ChunkViewEntity entity) {
            return new ChunkOut(
                    entity.getId(),
                    entity.getSeq(),
                    entity.getContent(),
                    entity.getParentId()
            );
        }
    }
}
