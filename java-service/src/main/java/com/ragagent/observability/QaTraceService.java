package com.ragagent.observability;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.ragagent.common.ApiException;
import com.ragagent.dto.ObservabilityDtos.QaTraceOut;
import com.ragagent.entity.MessageFeedbackEntity;
import com.ragagent.entity.QaTraceEntity;
import com.ragagent.mapper.MessageFeedbackMapper;
import com.ragagent.mapper.QaTraceMapper;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Service;

/**
 * 全链路问答 Trace 持久化与查询服务（严守租户隔离：跨租户查询统一返回 404）。
 */
@Service
public class QaTraceService {

    private static final Logger log = LoggerFactory.getLogger(QaTraceService.class);
    private static final int MAX_PREVIEW_CHARS = 500;
    private static final int MAX_LIST_LIMIT = 200;

    private final QaTraceMapper qaTraceMapper;
    private final MessageFeedbackMapper feedbackMapper;

    public QaTraceService(QaTraceMapper qaTraceMapper, MessageFeedbackMapper feedbackMapper) {
        this.qaTraceMapper = qaTraceMapper;
        this.feedbackMapper = feedbackMapper;
    }

    /** 持久化单条问答 Trace；可观测落库异常只记日志，绝不阻断主链路回答。 */
    public void recordQuietly(QaTraceEntity trace) {
        if (trace == null) {
            return;
        }
        try {
            if (trace.getRequestId() == null || trace.getRequestId().isBlank()) {
                trace.setRequestId("-");
            }
            if (trace.getAnswerPreview() != null && trace.getAnswerPreview().length() > MAX_PREVIEW_CHARS) {
                trace.setAnswerPreview(trace.getAnswerPreview().substring(0, MAX_PREVIEW_CHARS));
            }
            if (trace.getFallbackUsed() == null) {
                trace.setFallbackUsed(false);
            }
            if (trace.getCached() == null) {
                trace.setCached(false);
            }
            if (trace.getRefused() == null) {
                trace.setRefused(false);
            }
            if (trace.getRerankFallback() == null) {
                trace.setRerankFallback(false);
            }
            qaTraceMapper.insert(trace);
        } catch (RuntimeException ex) {
            log.warn("Failed to record qa_trace for request_id={}: {}", trace.getRequestId(), ex.getMessage());
        }
    }

    public QaTraceOut getByRequestId(Long userId, String requestId) {
        if (requestId == null || requestId.isBlank()) {
            throw ApiException.notFound("追踪记录不存在");
        }
        List<QaTraceEntity> rows = qaTraceMapper.selectList(
                new LambdaQueryWrapper<QaTraceEntity>()
                        .eq(QaTraceEntity::getUserId, userId)
                        .eq(QaTraceEntity::getRequestId, requestId.trim())
                        .orderByDesc(QaTraceEntity::getId)
                        .last("LIMIT 1")
        );
        if (rows.isEmpty()) {
            throw ApiException.notFound("追踪记录不存在");
        }
        QaTraceEntity trace = rows.get(0);
        MessageFeedbackEntity fb = trace.getMessageId() == null
                ? null
                : feedbackMapper.findByMessageAndUser(trace.getMessageId(), userId);
        return QaTraceOut.from(trace, fb);
    }

    public List<QaTraceOut> listTraces(
            Long userId,
            String rating,
            Boolean refused,
            Boolean citationValid,
            Boolean fallbackUsed,
            int limit
    ) {
        int safeLimit = Math.max(1, Math.min(limit <= 0 ? 50 : limit, MAX_LIST_LIMIT));
        String safeRating = (rating != null && !rating.isBlank()) ? rating.trim() : null;
        List<Long> ids = qaTraceMapper.findFilteredIdsByUser(
                userId, safeRating, refused, citationValid, fallbackUsed, safeLimit);
        if (ids == null || ids.isEmpty()) {
            return List.of();
        }
        // 使用 selectBatchIds 确保走 MyBatis-Plus autoResultMap 正确反序列化 JSONB 字段
        List<QaTraceEntity> entities = qaTraceMapper.selectBatchIds(ids);
        Map<Long, QaTraceEntity> byId = new LinkedHashMap<>();
        for (QaTraceEntity e : entities) {
            byId.put(e.getId(), e);
        }
        List<QaTraceEntity> ordered = new ArrayList<>(ids.size());
        List<Long> messageIds = new ArrayList<>();
        for (Long id : ids) {
            QaTraceEntity e = byId.get(id);
            if (e != null) {
                ordered.add(e);
                if (e.getMessageId() != null) {
                    messageIds.add(e.getMessageId());
                }
            }
        }
        Map<Long, MessageFeedbackEntity> feedbackByMsgId = new LinkedHashMap<>();
        if (!messageIds.isEmpty()) {
            for (MessageFeedbackEntity fb : feedbackMapper.findByUserAndMessageIds(userId, messageIds)) {
                feedbackByMsgId.put(fb.getMessageId(), fb);
            }
        }
        return ordered.stream()
                .map(t -> QaTraceOut.from(t, t.getMessageId() == null ? null : feedbackByMsgId.get(t.getMessageId())))
                .toList();
    }

    public static String preview(String answer) {
        if (answer == null) {
            return null;
        }
        return answer.length() > MAX_PREVIEW_CHARS ? answer.substring(0, MAX_PREVIEW_CHARS) : answer;
    }
}
