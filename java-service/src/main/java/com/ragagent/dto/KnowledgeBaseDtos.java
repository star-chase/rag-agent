package com.ragagent.dto;

import com.ragagent.entity.KnowledgeBaseEntity;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.Size;
import java.time.OffsetDateTime;

public final class KnowledgeBaseDtos {

    private KnowledgeBaseDtos() {
    }

    public record KnowledgeBaseCreateRequest(
            @NotBlank(message = "知识库名称不能为空")
            @Size(min = 1, max = 128, message = "知识库名称长度需在 1~128 之间")
            String name,

            @Size(max = 2000, message = "描述长度不能超过 2000")
            String description
    ) {
    }

    public record KnowledgeBaseUpdateRequest(
            @Size(min = 1, max = 128, message = "知识库名称长度需在 1~128 之间")
            String name,

            @Size(max = 2000, message = "描述长度不能超过 2000")
            String description
    ) {
    }

    public record KnowledgeBaseOut(
            Long id,
            String name,
            String description,
            Long ownerId,
            OffsetDateTime createdAt,
            OffsetDateTime updatedAt
    ) {
        public static KnowledgeBaseOut from(KnowledgeBaseEntity entity) {
            return new KnowledgeBaseOut(
                    entity.getId(),
                    entity.getName(),
                    entity.getDescription(),
                    entity.getOwnerId(),
                    entity.getCreatedAt(),
                    entity.getUpdatedAt()
            );
        }
    }

    public static class KnowledgeBaseWithStats {
        private Long id;
        private String name;
        private String description;
        private Long ownerId;
        private OffsetDateTime createdAt;
        private OffsetDateTime updatedAt;
        private Long documentCount = 0L;
        private Long readyCount = 0L;

        public Long getId() {
            return id;
        }

        public void setId(Long id) {
            this.id = id;
        }

        public String getName() {
            return name;
        }

        public void setName(String name) {
            this.name = name;
        }

        public String getDescription() {
            return description;
        }

        public void setDescription(String description) {
            this.description = description;
        }

        public Long getOwnerId() {
            return ownerId;
        }

        public void setOwnerId(Long ownerId) {
            this.ownerId = ownerId;
        }

        public OffsetDateTime getCreatedAt() {
            return createdAt;
        }

        public void setCreatedAt(OffsetDateTime createdAt) {
            this.createdAt = createdAt;
        }

        public OffsetDateTime getUpdatedAt() {
            return updatedAt;
        }

        public void setUpdatedAt(OffsetDateTime updatedAt) {
            this.updatedAt = updatedAt;
        }

        public Long getDocumentCount() {
            return documentCount == null ? 0L : documentCount;
        }

        public void setDocumentCount(Long documentCount) {
            this.documentCount = documentCount == null ? 0L : documentCount;
        }

        public Long getReadyCount() {
            return readyCount == null ? 0L : readyCount;
        }

        public void setReadyCount(Long readyCount) {
            this.readyCount = readyCount == null ? 0L : readyCount;
        }
    }
}
