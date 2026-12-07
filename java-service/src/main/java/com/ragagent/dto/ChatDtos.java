package com.ragagent.dto;

import com.ragagent.entity.ConversationEntity;
import com.ragagent.entity.MessageEntity;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.Size;
import java.time.OffsetDateTime;
import java.util.List;
import java.util.Map;

public final class ChatDtos {

    private ChatDtos() {
    }

    public record ConversationCreateRequest(
            @NotNull(message = "knowledge_base_id 不能为空")
            Long knowledgeBaseId,

            @Size(max = 255, message = "会话标题不能超过 255 字符")
            String title
    ) {
        public String resolvedTitle() {
            return (title == null || title.isBlank()) ? "新对话" : title.trim();
        }
    }

    public record ConversationOut(
            Long id,
            Long knowledgeBaseId,
            String title,
            OffsetDateTime createdAt,
            OffsetDateTime updatedAt
    ) {
        public static ConversationOut from(ConversationEntity entity) {
            return new ConversationOut(
                    entity.getId(),
                    entity.getKnowledgeBaseId(),
                    entity.getTitle(),
                    entity.getCreatedAt(),
                    entity.getUpdatedAt()
            );
        }
    }

    public record MessageOut(
            Long id,
            Long conversationId,
            String role,
            String content,
            List<Map<String, Object>> sources,
            OffsetDateTime createdAt
    ) {
        public static MessageOut from(MessageEntity entity) {
            return new MessageOut(
                    entity.getId(),
                    entity.getConversationId(),
                    entity.getRole(),
                    entity.getContent(),
                    entity.getSources(),
                    entity.getCreatedAt()
            );
        }
    }

    public record AskRequest(
            @NotBlank(message = "问题不能为空")
            @Size(min = 1, max = 4000, message = "问题长度需在 1~4000 之间")
            String question
    ) {
    }

    public record AskResponse(
            String answer,
            List<Map<String, Object>> sources,
            boolean cached
    ) {
    }
}
