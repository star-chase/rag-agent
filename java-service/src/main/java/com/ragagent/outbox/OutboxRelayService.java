package com.ragagent.outbox;

import com.ragagent.client.PythonAiClient;
import com.ragagent.config.RagProperties;
import com.ragagent.config.RagProperties.Outbox;
import com.ragagent.dto.InternalAiDtos.IngestResponse;
import com.ragagent.entity.AgentPendingActionEntity;
import com.ragagent.entity.AuditLogEntity;
import com.ragagent.entity.DocumentEntity;
import com.ragagent.entity.OutboxEventEntity;
import com.ragagent.mapper.AgentPendingActionMapper;
import com.ragagent.mapper.AuditLogMapper;
import com.ragagent.mapper.DocumentMapper;
import com.ragagent.mapper.OutboxEventMapper;
import com.ragagent.observability.RagMetrics;
import com.ragagent.security.RequestIdFilter;
import jakarta.annotation.PostConstruct;
import java.sql.Connection;
import java.time.OffsetDateTime;
import java.time.ZoneOffset;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ThreadLocalRandom;
import javax.sql.DataSource;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.slf4j.MDC;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Service;
import org.springframework.transaction.support.TransactionTemplate;

/**
 * Transactional Outbox 中继服务：
 * <ol>
 *   <li>支持业务事务提交后立即派发（{@link #dispatchNow(Long)}）保持 Happy Path 亚 10ms 延迟；</li>
 *   <li>后台定时扫描（PostgreSQL 使用 {@code FOR UPDATE SKIP LOCKED}，H2 自动回落标准行锁）兜底崩溃未发与瞬时故障；</li>
 *   <li>抢占与状态回写均采用毫秒级短事务，HTTP 派发期间零数据库连接占用；</li>
 *   <li>支持僵尸锁回收与耗尽重试后的死信（DLQ）原子终态补偿（回写文档与待确认操作为 failed 并落审计）。</li>
 * </ol>
 */
@Service
public class OutboxRelayService {

    public static final String AGENT_DLQ_FAIL_MESSAGE = "提交摄入失败，文档已恢复为 failed，请重新发起重试";
    private static final Logger log = LoggerFactory.getLogger(OutboxRelayService.class);

    private final OutboxEventMapper outboxEventMapper;
    private final DocumentMapper documentMapper;
    private final AgentPendingActionMapper pendingActionMapper;
    private final AuditLogMapper auditLogMapper;
    private final PythonAiClient pythonAiClient;
    private final TransactionTemplate transactionTemplate;
    private final RagProperties properties;
    private final RagMetrics ragMetrics;
    private final DataSource dataSource;
    private volatile boolean postgresDialect;

    public OutboxRelayService(
            OutboxEventMapper outboxEventMapper,
            DocumentMapper documentMapper,
            AgentPendingActionMapper pendingActionMapper,
            AuditLogMapper auditLogMapper,
            PythonAiClient pythonAiClient,
            TransactionTemplate transactionTemplate,
            RagProperties properties,
            RagMetrics ragMetrics,
            DataSource dataSource
    ) {
        this.outboxEventMapper = outboxEventMapper;
        this.documentMapper = documentMapper;
        this.pendingActionMapper = pendingActionMapper;
        this.auditLogMapper = auditLogMapper;
        this.pythonAiClient = pythonAiClient;
        this.transactionTemplate = transactionTemplate;
        this.properties = properties;
        this.ragMetrics = ragMetrics;
        this.dataSource = dataSource;
    }

    @PostConstruct
    void init() {
        this.postgresDialect = detectPostgres();
        ragMetrics.registerOutboxGauges(
                () -> safeCount(OutboxEventEntity.STATUS_PENDING),
                () -> safeCount(OutboxEventEntity.STATUS_DEAD)
        );
    }

    public record DispatchOutcome(boolean sent, boolean deadLettered, IngestResponse ingestResponse) {
    }

    /** 事务提交后立即尝试派发单条事件；若已被后台扫描抢占则幂等返回。 */
    public DispatchOutcome dispatchNow(Long eventId) {
        if (eventId == null) {
            return new DispatchOutcome(false, false, null);
        }
        OutboxEventEntity claimed = transactionTemplate.execute(status -> {
            int updated = outboxEventMapper.claimPendingById(eventId, now());
            if (updated == 0) {
                return null;
            }
            return outboxEventMapper.selectById(eventId);
        });
        if (claimed == null) {
            return new DispatchOutcome(false, false, null);
        }
        return deliverClaimedEvent(claimed);
    }

    /** 定时扫描入口：由 rag.outbox.scheduler-enabled 控制启停。 */
    @Scheduled(fixedDelayString = "${rag.outbox.poll-interval-ms:2000}")
    public void scheduledPoll() {
        Outbox cfg = properties.getOutbox();
        if (!cfg.isEnabled() || !cfg.isSchedulerEnabled()) {
            return;
        }
        try {
            recoverStaleLocks();
            pollOnce();
        } catch (RuntimeException ex) {
            log.warn("Outbox scheduled poll error: {}", ex.getMessage());
        }
    }

    /** 回收超时卡在 processing 的僵尸锁（如实例在 HTTP 派发中途 SIGKILL）。 */
    public int recoverStaleLocks() {
        OffsetDateTime staleBefore = now().minusSeconds(Math.max(1L, properties.getOutbox().getStaleLockSeconds()));
        Integer recovered = transactionTemplate.execute(status -> outboxEventMapper.recoverStaleProcessing(staleBefore));
        int count = recovered == null ? 0 : recovered;
        if (count > 0) {
            log.warn("Recovered {} stale processing outbox events", count);
        }
        return count;
    }

    /** 扫描并派发一批到期的 pending 事件（测试可直接调用）。 */
    public int pollOnce() {
        int batchSize = Math.max(1, properties.getOutbox().getBatchSize());
        List<OutboxEventEntity> claimed = transactionTemplate.execute(status -> {
            OffsetDateTime current = now();
            List<Long> dueIds = postgresDialect
                    ? outboxEventMapper.findDuePendingIdsPostgres(current, batchSize)
                    : outboxEventMapper.findDuePendingIdsStandard(current, batchSize);
            if (dueIds == null || dueIds.isEmpty()) {
                return List.<OutboxEventEntity>of();
            }
            List<OutboxEventEntity> locked = new ArrayList<>(dueIds.size());
            for (Long id : dueIds) {
                if (outboxEventMapper.claimPendingById(id, current) > 0) {
                    OutboxEventEntity e = outboxEventMapper.selectById(id);
                    if (e != null) {
                        locked.add(e);
                    }
                }
            }
            return locked;
        });
        if (claimed == null || claimed.isEmpty()) {
            return 0;
        }
        for (OutboxEventEntity event : claimed) {
            deliverClaimedEvent(event);
        }
        return claimed.size();
    }

    private DispatchOutcome deliverClaimedEvent(OutboxEventEntity event) {
        String prevReqId = MDC.get(RequestIdFilter.MDC_KEY);
        if (event.getRequestId() != null && !event.getRequestId().isBlank()) {
            MDC.put(RequestIdFilter.MDC_KEY, event.getRequestId());
        }
        try {
            Map<String, Object> payload = event.getPayload();
            Long docId = longFrom(payload, "document_id", event.getAggregateId());
            Long userId = longFrom(payload, "user_id", null);
            Long actionId = longFrom(payload, "action_id", null);
            if (docId == null || userId == null) {
                markDeadAndCompensate(event, docId, userId, actionId, "Outbox payload 缺少 document_id 或 user_id");
                return new DispatchOutcome(false, true, null);
            }

            IngestResponse resp = pythonAiClient.triggerIngest(docId, userId, null, event.getEventKey());
            transactionTemplate.executeWithoutResult(status -> {
                OutboxEventEntity done = new OutboxEventEntity();
                done.setId(event.getId());
                done.setStatus(OutboxEventEntity.STATUS_SENT);
                done.setAttempts((event.getAttempts() == null ? 0 : event.getAttempts()) + 1);
                done.setLockedAt(null);
                done.setLastError(null);
                outboxEventMapper.updateById(done);
            });
            ragMetrics.recordOutboxEvent(event.getEventType(), "sent");
            return new DispatchOutcome(true, false, resp);
        } catch (RuntimeException ex) {
            int nextAttempts = (event.getAttempts() == null ? 0 : event.getAttempts()) + 1;
            int maxAttempts = event.getMaxAttempts() != null
                    ? Math.max(1, event.getMaxAttempts())
                    : Math.max(1, properties.getOutbox().getMaxAttempts());
            String rawErr = ex.getMessage() != null ? ex.getMessage() : "触发 AI 摄入失败";
            String boundedErr = rawErr.length() > 1000 ? rawErr.substring(0, 1000) : rawErr;
            Map<String, Object> payload = event.getPayload();
            Long docId = longFrom(payload, "document_id", event.getAggregateId());
            Long userId = longFrom(payload, "user_id", null);
            Long actionId = longFrom(payload, "action_id", null);

            if (nextAttempts >= maxAttempts) {
                log.error("Outbox event_id={} event_key={} exhausted {}/{} attempts -> DLQ: {}",
                        event.getId(), event.getEventKey(), nextAttempts, maxAttempts, boundedErr);
                markDeadAndCompensate(event, docId, userId, actionId, boundedErr);
                return new DispatchOutcome(false, true, null);
            }

            long backoffSec = computeBackoffSeconds(nextAttempts);
            OffsetDateTime nextRetryAt = now().plusSeconds(backoffSec);
            log.warn("Outbox event_id={} event_key={} attempt {}/{} failed, retry in {}s: {}",
                    event.getId(), event.getEventKey(), nextAttempts, maxAttempts, backoffSec, boundedErr);
            transactionTemplate.executeWithoutResult(status -> {
                OutboxEventEntity retry = new OutboxEventEntity();
                retry.setId(event.getId());
                retry.setStatus(OutboxEventEntity.STATUS_PENDING);
                retry.setAttempts(nextAttempts);
                retry.setLockedAt(null);
                retry.setNextRetryAt(nextRetryAt);
                retry.setLastError(boundedErr);
                outboxEventMapper.updateById(retry);
            });
            ragMetrics.recordOutboxEvent(event.getEventType(), "retried");
            return new DispatchOutcome(false, false, null);
        } finally {
            if (prevReqId != null) {
                MDC.put(RequestIdFilter.MDC_KEY, prevReqId);
            } else {
                MDC.remove(RequestIdFilter.MDC_KEY);
            }
        }
    }

    private void markDeadAndCompensate(
            OutboxEventEntity event,
            Long docId,
            Long userId,
            Long actionId,
            String boundedErr
    ) {
        int finalAttempts = (event.getAttempts() == null ? 0 : event.getAttempts()) + 1;
        transactionTemplate.executeWithoutResult(status -> {
            OutboxEventEntity dead = new OutboxEventEntity();
            dead.setId(event.getId());
            dead.setStatus(OutboxEventEntity.STATUS_DEAD);
            dead.setAttempts(finalAttempts);
            dead.setLockedAt(null);
            dead.setLastError(boundedErr);
            outboxEventMapper.updateById(dead);

            if (docId != null) {
                DocumentEntity doc = documentMapper.selectById(docId);
                if (doc != null && DocumentEntity.STATUS_PENDING.equals(doc.getStatus())) {
                    doc.setStatus(DocumentEntity.STATUS_FAILED);
                    doc.setErrorMessage(boundedErr);
                    documentMapper.updateById(doc);
                }
            }

            if (actionId != null) {
                AgentPendingActionEntity existing = pendingActionMapper.selectById(actionId);
                if (existing != null && AgentPendingActionEntity.STATUS_EXECUTED.equals(existing.getStatus())) {
                    AgentPendingActionEntity failed = new AgentPendingActionEntity();
                    failed.setId(actionId);
                    failed.setStatus(AgentPendingActionEntity.STATUS_FAILED);
                    failed.setResultMessage(AGENT_DLQ_FAIL_MESSAGE);
                    pendingActionMapper.updateById(failed);

                    AuditLogEntity audit = new AuditLogEntity();
                    audit.setUserId(userId != null ? userId : existing.getUserId());
                    audit.setActor("system");
                    audit.setAction("document.retry_ingest_dispatch_failed");
                    audit.setResourceType("document");
                    audit.setResourceId(docId != null ? docId : existing.getResourceId());
                    audit.setAgentRunId(existing.getAgentRunId());
                    audit.setPendingActionId(actionId);
                    audit.setDetail(boundedErr);
                    auditLogMapper.insert(audit);
                }
            }
        });
        ragMetrics.recordOutboxEvent(event.getEventType(), "dead");
    }

    private long computeBackoffSeconds(int attempt) {
        long base = Math.max(1L, properties.getOutbox().getBaseBackoffSeconds());
        long max = Math.max(base, properties.getOutbox().getMaxBackoffSeconds());
        long exp = base;
        for (int i = 1; i < attempt; i++) {
            if (exp >= max / 2) {
                exp = max;
                break;
            }
            exp *= 2;
        }
        exp = Math.min(exp, max);
        long jitter = exp > 1 ? ThreadLocalRandom.current().nextLong(0, Math.max(1L, exp / 4) + 1) : 0L;
        return Math.min(max, exp + jitter);
    }

    private boolean detectPostgres() {
        try (Connection conn = dataSource.getConnection()) {
            String product = conn.getMetaData().getDatabaseProductName();
            return product != null && product.toLowerCase().contains("postgres");
        } catch (Exception ex) {
            return false;
        }
    }

    private long safeCount(String status) {
        try {
            return outboxEventMapper.countByStatus(status);
        } catch (Exception ex) {
            return 0L;
        }
    }

    private static Long longFrom(Map<String, Object> map, String key, Long fallback) {
        if (map == null) {
            return fallback;
        }
        Object v = map.get(key);
        if (v instanceof Number n) {
            return n.longValue();
        }
        if (v instanceof String s && !s.isBlank()) {
            try {
                return Long.parseLong(s.trim());
            } catch (NumberFormatException ignored) {
                return fallback;
            }
        }
        return fallback;
    }

    private static OffsetDateTime now() {
        return OffsetDateTime.now(ZoneOffset.UTC);
    }
}
