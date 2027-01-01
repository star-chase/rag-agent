package com.ragagent.observability;

import com.ragagent.common.ApiException;
import com.ragagent.dto.ObservabilityDtos.FeedbackOut;
import com.ragagent.dto.ObservabilityDtos.FeedbackRequest;
import com.ragagent.entity.ConversationEntity;
import com.ragagent.entity.MessageEntity;
import com.ragagent.entity.MessageFeedbackEntity;
import com.ragagent.mapper.ConversationMapper;
import com.ragagent.mapper.MessageFeedbackMapper;
import com.ragagent.mapper.MessageMapper;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

/**
 * 助手消息点赞/点踩反馈服务：校验消息归属且仅允许对 assistant 消息评价，支持同一用户幂等更新。
 */
@Service
public class FeedbackService {

    private final MessageMapper messageMapper;
    private final ConversationMapper conversationMapper;
    private final MessageFeedbackMapper feedbackMapper;
    private final RagMetrics ragMetrics;

    public FeedbackService(
            MessageMapper messageMapper,
            ConversationMapper conversationMapper,
            MessageFeedbackMapper feedbackMapper,
            RagMetrics ragMetrics
    ) {
        this.messageMapper = messageMapper;
        this.conversationMapper = conversationMapper;
        this.feedbackMapper = feedbackMapper;
        this.ragMetrics = ragMetrics;
    }

    @Transactional
    public FeedbackOut submitFeedback(Long userId, Long messageId, FeedbackRequest request) {
        MessageEntity msg = messageMapper.selectById(messageId);
        if (msg == null || !"assistant".equals(msg.getRole())) {
            throw ApiException.notFound("消息不存在");
        }
        ConversationEntity conv = conversationMapper.selectById(msg.getConversationId());
        if (conv == null || !userId.equals(conv.getUserId())) {
            // 跨租户访问统一 404 防资源枚举
            throw ApiException.notFound("消息不存在");
        }

        String reason = (request.reasonCode() == null || request.reasonCode().isBlank())
                ? null
                : request.reasonCode().trim();
        String comment = (request.comment() == null || request.comment().isBlank())
                ? null
                : request.comment().trim();

        MessageFeedbackEntity existing = feedbackMapper.findByMessageAndUser(messageId, userId);
        if (existing != null) {
            existing.setRating(request.rating());
            existing.setReasonCode(reason);
            existing.setComment(comment);
            feedbackMapper.updateById(existing);
            ragMetrics.recordFeedback(request.rating(), reason);
            return FeedbackOut.from(feedbackMapper.selectById(existing.getId()));
        }

        MessageFeedbackEntity entity = new MessageFeedbackEntity();
        entity.setMessageId(messageId);
        entity.setUserId(userId);
        entity.setConversationId(conv.getId());
        entity.setRating(request.rating());
        entity.setReasonCode(reason);
        entity.setComment(comment);
        feedbackMapper.insert(entity);
        ragMetrics.recordFeedback(request.rating(), reason);
        return FeedbackOut.from(feedbackMapper.selectById(entity.getId()));
    }
}
