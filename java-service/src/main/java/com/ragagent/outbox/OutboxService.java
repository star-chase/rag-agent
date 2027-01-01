package com.ragagent.outbox;

import com.ragagent.config.RagProperties;
import com.ragagent.entity.OutboxEventEntity;
import com.ragagent.mapper.OutboxEventMapper;
import com.ragagent.observability.RagMetrics;
import com.ragagent.security.RequestIdFilter;
import java.time.OffsetDateTime;
import java.time.ZoneOffset;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.UUID;
import org.slf4j.MDC;
import org.springframework.stereotype.Service;

/**
 * Transactional Outbox 写入端：必须在业务写操作（文档落库 / 重试 / Agent 确认）的同一 ACID 事务内调用。
 */
@Service
public class OutboxService {

    private final OutboxEventMapper outboxEventMapper;
    private final RagProperties properties;
    private final RagMetrics ragMetrics;

    public OutboxService(
            OutboxEventMapper outboxEventMapper,
            RagProperties properties,
            RagMetrics ragMetrics
    ) {
        this.outboxEventMapper = outboxEventMapper;
        this.properties = properties;
        this.ragMetrics = ragMetrics;
    }

    /**
     * 在当前业务事务中原子写入一条文档摄入 Outbox 事件。
     *
     * @param docId    文档 ID
     * @param userId   文档所属租户用户 ID
     * @param actionId 可选，关联的 AgentPendingAction ID（死信终态补偿时联动回写 action=failed + 审计）
     * @param source   触发来源（upload / retry / agent_confirm）
     * @param eventKey 可选确定性幂等键；为空时自动生成唯一键
     */
    public OutboxEventEntity enqueueDocumentIngest(
            Long docId,
            Long userId,
            Long actionId,
            String source,
            String eventKey
    ) {
        String resolvedKey = (eventKey == null || eventKey.isBlank())
                ? "ingest:doc:" + docId + ":" + UUID.randomUUID().toString().replace("-", "").substring(0, 16)
                : eventKey.trim();
        String requestId = MDC.get(RequestIdFilter.MDC_KEY);

        Map<String, Object> payload = new LinkedHashMap<>();
        payload.put("document_id", docId);
        payload.put("user_id", userId);
        if (actionId != null) {
            payload.put("action_id", actionId);
        }
        payload.put("source", source == null ? "unknown" : source);

        OutboxEventEntity event = new OutboxEventEntity();
        event.setEventKey(resolvedKey);
        event.setAggregateType(OutboxEventEntity.AGGREGATE_DOCUMENT);
        event.setAggregateId(docId);
        event.setEventType(OutboxEventEntity.EVENT_DOCUMENT_INGEST);
        event.setPayload(payload);
        event.setStatus(OutboxEventEntity.STATUS_PENDING);
        event.setAttempts(0);
        event.setMaxAttempts(Math.max(1, properties.getOutbox().getMaxAttempts()));
        event.setNextRetryAt(OffsetDateTime.now(ZoneOffset.UTC));
        event.setRequestId((requestId == null || requestId.isBlank()) ? null : requestId);

        outboxEventMapper.insert(event);
        ragMetrics.recordOutboxEvent(event.getEventType(), "enqueued");
        return event;
    }
}
