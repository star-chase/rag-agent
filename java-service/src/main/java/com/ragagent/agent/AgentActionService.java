package com.ragagent.agent;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.ragagent.agent.tool.ToolContext;
import com.ragagent.common.ApiException;
import com.ragagent.config.AgentProperties;
import com.ragagent.dto.AgentDtos.ActionResultOut;
import com.ragagent.dto.AgentDtos.PendingActionOut;
import com.ragagent.entity.AgentPendingActionEntity;
import com.ragagent.entity.AuditLogEntity;
import com.ragagent.entity.DocumentEntity;
import com.ragagent.entity.OutboxEventEntity;
import com.ragagent.mapper.AgentPendingActionMapper;
import com.ragagent.mapper.AuditLogMapper;
import com.ragagent.mapper.DocumentMapper;
import com.ragagent.outbox.OutboxRelayService;
import com.ragagent.outbox.OutboxRelayService.DispatchOutcome;
import com.ragagent.outbox.OutboxService;
import com.ragagent.service.RateLimitService;
import java.time.OffsetDateTime;
import java.time.ZoneOffset;
import java.util.List;
import java.util.UUID;
import java.util.regex.Pattern;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.dao.DuplicateKeyException;
import org.springframework.stereotype.Service;
import org.springframework.transaction.support.TransactionTemplate;

/**
 * Agent 写操作的安全边界：
 * <ol>
 *   <li>LLM 只能通过工具"提议"（propose），生成一条绑定当前用户、带过期时间的 pending action；</li>
 *   <li>真正执行（confirm）只能由用户本人携带 JWT 调用确认接口触发，LLM 无法自我确认；</li>
 *   <li>confirm 在一个事务里：行锁 action → 条件更新文档（UPDATE ... WHERE status='failed'，命中行数决定是否获胜）
 *       → 写审计 → 标记 executed；与 REST 重试接口并发时只有一方能获胜并触发摄入；</li>
 *   <li>重复确认走幂等重放（返回第一次的结果），不会二次触发摄入；</li>
 *   <li>外部副作用（调 Python 摄入）放在事务提交之后。</li>
 * </ol>
 */
@Service
public class AgentActionService {

    public static final String TOOL_RETRY_DOCUMENT = "retry_failed_document";
    public static final String RESOURCE_DOCUMENT = "document";
    private static final Pattern TOKEN_PATTERN = Pattern.compile("^[a-f0-9]{32}$");
    private static final Logger log = LoggerFactory.getLogger(AgentActionService.class);

    private final DocumentMapper documentMapper;
    private final AgentPendingActionMapper pendingActionMapper;
    private final AuditLogMapper auditLogMapper;
    private final OutboxService outboxService;
    private final OutboxRelayService outboxRelayService;
    private final RateLimitService rateLimitService;
    private final TransactionTemplate transactionTemplate;
    private final AgentProperties properties;
    /** 提议事务带超时（= 单工具超时）：写工具在 Agent 线程同步执行，慢事务回滚而不是在后台悄悄提交。 */
    private final TransactionTemplate proposeTx;

    public AgentActionService(
            DocumentMapper documentMapper,
            AgentPendingActionMapper pendingActionMapper,
            AuditLogMapper auditLogMapper,
            OutboxService outboxService,
            OutboxRelayService outboxRelayService,
            RateLimitService rateLimitService,
            TransactionTemplate transactionTemplate,
            AgentProperties properties
    ) {
        this.documentMapper = documentMapper;
        this.pendingActionMapper = pendingActionMapper;
        this.auditLogMapper = auditLogMapper;
        this.outboxService = outboxService;
        this.outboxRelayService = outboxRelayService;
        this.rateLimitService = rateLimitService;
        this.transactionTemplate = transactionTemplate;
        this.properties = properties;
        this.proposeTx = new TransactionTemplate(transactionTemplate.getTransactionManager());
        this.proposeTx.setTimeout(Math.max(1, properties.getToolTimeoutSeconds()));
    }

    /** 由 retry_failed_document 工具调用：只生成待确认操作，不改文档状态。同一文档的未过期提议会被复用（幂等）。 */
    public PendingActionOut proposeRetry(ToolContext ctx, Long documentId, String reason) {
        try {
            return proposeTx.execute(status -> doPropose(ctx, documentId, reason));
        } catch (DuplicateKeyException ex) {
            // 并发提议撞上部分唯一索引（PostgreSQL），说明另一条已插入成功，复用它
            AgentPendingActionEntity existing = findOpen(ctx.userId(), documentId, now());
            if (existing == null) {
                throw ApiException.conflict("操作正在处理中，请稍后重试");
            }
            DocumentEntity doc = documentMapper.findOwnedById(existing.getResourceId(), ctx.userId());
            return PendingActionOut.from(existing, describe(existing.getResourceId(), doc == null ? null : doc.getFilename()));
        }
    }

    private PendingActionOut doPropose(ToolContext ctx, Long documentId, String reason) {
        DocumentEntity doc = documentMapper.findOwnedById(documentId, ctx.userId());
        if (doc == null) {
            // 越权与不存在统一 404 语义，不泄露其它租户的文档是否存在
            throw ApiException.notFound("文档不存在");
        }
        if (!DocumentEntity.STATUS_FAILED.equals(doc.getStatus())) {
            throw ApiException.conflict("文档当前状态为 " + doc.getStatus() + "，只有 failed 状态的文档可以重试摄入");
        }
        OffsetDateTime now = now();
        expireStale(ctx.userId(), documentId, now);
        AgentPendingActionEntity existing = findOpen(ctx.userId(), documentId, now);
        if (existing != null) {
            return PendingActionOut.from(existing, describe(documentId, doc.getFilename()));
        }
        AgentPendingActionEntity action = new AgentPendingActionEntity();
        action.setActionToken(UUID.randomUUID().toString().replace("-", ""));
        action.setUserId(ctx.userId());
        action.setConversationId(ctx.conversationId());
        action.setAgentRunId(ctx.runId());
        action.setToolName(TOOL_RETRY_DOCUMENT);
        action.setResourceType(RESOURCE_DOCUMENT);
        action.setResourceId(documentId);
        action.setStatus(AgentPendingActionEntity.STATUS_PENDING);
        action.setExpiresAt(now.plusMinutes(properties.getPendingActionTtlMinutes()));
        pendingActionMapper.insert(action);
        audit(ctx.userId(), "agent", "agent.propose_retry_ingest", documentId, ctx.runId(), action.getId(),
                reason == null ? null : "reason=" + reason);
        return PendingActionOut.from(action, describe(documentId, doc.getFilename()));
    }

    /** 用户确认执行。幂等：已执行/已失败/已拒绝的 action 再次确认直接重放结果。 */
    public ActionResultOut confirm(Long userId, String actionToken) {
        rateLimitService.checkActionRateLimit(userId);
        requireTokenFormat(actionToken);
        ConfirmOutcome outcome = transactionTemplate.execute(status -> doConfirm(userId, actionToken));
        if (outcome == null) {
            throw ApiException.notFound("待确认操作不存在");
        }
        if (outcome.error() != null) {
            throw outcome.error();
        }
        AgentPendingActionEntity action = outcome.action();
        if (outcome.replayed()) {
            DocumentEntity doc = documentMapper.findOwnedById(action.getResourceId(), userId);
            return new ActionResultOut(actionToken, action.getStatus(), true, action.getResultMessage(),
                    action.getResourceId(), doc == null ? null : doc.getStatus());
        }
        String docStatus = outcome.document() == null ? null : outcome.document().getStatus();
        if (outcome.outboxEventId() != null) {
            // 事务已提交（doc=pending + action=executed + audit + outbox_event 同事务落库），立即触发派发；
            // 瞬时失败由 OutboxRelay 后台指数退避重试，仅当耗尽重试进入 DLQ 时才原子补偿为 failed。
            DispatchOutcome dispatch = outboxRelayService.dispatchNow(outcome.outboxEventId());
            if (dispatch.deadLettered()) {
                DocumentEntity refreshed = documentMapper.selectById(action.getResourceId());
                docStatus = refreshed != null ? refreshed.getStatus() : DocumentEntity.STATUS_FAILED;
                return new ActionResultOut(
                        actionToken,
                        AgentPendingActionEntity.STATUS_FAILED,
                        false,
                        OutboxRelayService.AGENT_DLQ_FAIL_MESSAGE,
                        action.getResourceId(),
                        docStatus
                );
            }
            if (dispatch.ingestResponse() != null && "sync".equalsIgnoreCase(dispatch.ingestResponse().mode())) {
                DocumentEntity refreshed = documentMapper.selectById(action.getResourceId());
                if (refreshed != null) {
                    docStatus = refreshed.getStatus();
                }
            }
        }
        return new ActionResultOut(actionToken, action.getStatus(), false, action.getResultMessage(),
                action.getResourceId(), docStatus);
    }

    private ConfirmOutcome doConfirm(Long userId, String token) {
        AgentPendingActionEntity action = pendingActionMapper.selectOwnedForUpdate(token, userId);
        if (action == null) {
            return ConfirmOutcome.error(ApiException.notFound("待确认操作不存在"));
        }
        switch (action.getStatus()) {
            case AgentPendingActionEntity.STATUS_EXECUTED,
                    AgentPendingActionEntity.STATUS_FAILED,
                    AgentPendingActionEntity.STATUS_REJECTED -> {
                return ConfirmOutcome.replay(action);
            }
            case AgentPendingActionEntity.STATUS_CANCELLED -> {
                return ConfirmOutcome.error(ApiException.conflict("该操作已取消"));
            }
            case AgentPendingActionEntity.STATUS_EXPIRED -> {
                return ConfirmOutcome.error(ApiException.conflict("该操作已过期，请重新发起"));
            }
            default -> {
                // pending，继续
            }
        }
        OffsetDateTime now = now();
        if (action.getExpiresAt() != null && !action.getExpiresAt().isAfter(now)) {
            action.setStatus(AgentPendingActionEntity.STATUS_EXPIRED);
            pendingActionMapper.updateById(action);
            // 返回而不是抛出，保证 expired 标记随事务提交
            return ConfirmOutcome.error(ApiException.conflict("该操作已过期，请重新发起"));
        }
        if (!TOOL_RETRY_DOCUMENT.equals(action.getToolName())) {
            return reject(action, null, "不支持的操作类型", now);
        }
        DocumentEntity owned = documentMapper.findOwnedById(action.getResourceId(), userId);
        if (owned == null) {
            return reject(action, null, "文档不存在或已删除", now);
        }
        // 与 REST 重试共用同一个条件更新：受影响行数决定谁赢，只有赢家在提交后触发摄入
        if (documentMapper.markPendingIfFailed(owned.getId()) == 0) {
            DocumentEntity current = documentMapper.selectById(owned.getId());
            String st = current == null ? "deleted" : current.getStatus();
            return reject(action, current, "文档当前状态为 " + st + "，无需重试", now);
        }
        DocumentEntity locked = documentMapper.selectById(owned.getId());
        action.setStatus(AgentPendingActionEntity.STATUS_EXECUTED);
        action.setExecutedAt(now);
        action.setResultMessage("已重新提交摄入");
        pendingActionMapper.updateById(action);
        audit(userId, "user", "document.retry_ingest", locked.getId(), action.getAgentRunId(), action.getId(),
                "confirmed agent action " + action.getActionToken());
        OutboxEventEntity outbox = outboxService.enqueueDocumentIngest(
                locked.getId(),
                userId,
                action.getId(),
                "agent_confirm",
                "ingest:action:" + action.getActionToken()
        );
        return new ConfirmOutcome(action, locked, outbox.getId(), false, null);
    }

    private ConfirmOutcome reject(AgentPendingActionEntity action, DocumentEntity doc, String message, OffsetDateTime now) {
        action.setStatus(AgentPendingActionEntity.STATUS_REJECTED);
        action.setExecutedAt(now);
        action.setResultMessage(message);
        pendingActionMapper.updateById(action);
        audit(action.getUserId(), "user", "agent.retry_ingest_rejected", action.getResourceId(), action.getAgentRunId(),
                action.getId(), message);
        return new ConfirmOutcome(action, doc, null, false, null);
    }

    public ActionResultOut cancel(Long userId, String actionToken) {
        rateLimitService.checkActionRateLimit(userId);
        requireTokenFormat(actionToken);
        ConfirmOutcome outcome = transactionTemplate.execute(status -> {
            AgentPendingActionEntity action = pendingActionMapper.selectOwnedForUpdate(actionToken, userId);
            if (action == null) {
                return ConfirmOutcome.error(ApiException.notFound("待确认操作不存在"));
            }
            if (AgentPendingActionEntity.STATUS_CANCELLED.equals(action.getStatus())) {
                return ConfirmOutcome.replay(action);
            }
            if (!AgentPendingActionEntity.STATUS_PENDING.equals(action.getStatus())) {
                return ConfirmOutcome.error(ApiException.conflict("该操作当前状态为 " + action.getStatus() + "，无法取消"));
            }
            action.setStatus(AgentPendingActionEntity.STATUS_CANCELLED);
            action.setResultMessage("用户已取消");
            pendingActionMapper.updateById(action);
            audit(userId, "user", "agent.cancel_action", action.getResourceId(), action.getAgentRunId(), action.getId(), null);
            return new ConfirmOutcome(action, null, null, false, null);
        });
        if (outcome == null) {
            throw ApiException.notFound("待确认操作不存在");
        }
        if (outcome.error() != null) {
            throw outcome.error();
        }
        AgentPendingActionEntity action = outcome.action();
        return new ActionResultOut(actionToken, action.getStatus(), outcome.replayed(), action.getResultMessage(),
                action.getResourceId(), null);
    }

    private void expireStale(Long userId, Long documentId, OffsetDateTime now) {
        pendingActionMapper.expireStale(userId, TOOL_RETRY_DOCUMENT, documentId, now);
    }

    private AgentPendingActionEntity findOpen(Long userId, Long documentId, OffsetDateTime now) {
        List<AgentPendingActionEntity> rows = pendingActionMapper.selectList(openQuery(userId, documentId)
                .gt(AgentPendingActionEntity::getExpiresAt, now)
                .orderByDesc(AgentPendingActionEntity::getId));
        return rows.isEmpty() ? null : rows.get(0);
    }

    private LambdaQueryWrapper<AgentPendingActionEntity> openQuery(Long userId, Long documentId) {
        return new LambdaQueryWrapper<AgentPendingActionEntity>()
                .eq(AgentPendingActionEntity::getUserId, userId)
                .eq(AgentPendingActionEntity::getToolName, TOOL_RETRY_DOCUMENT)
                .eq(AgentPendingActionEntity::getResourceId, documentId)
                .eq(AgentPendingActionEntity::getStatus, AgentPendingActionEntity.STATUS_PENDING);
    }

    private void audit(Long userId, String actor, String action, Long resourceId, Long runId, Long pendingId, String detail) {
        AuditLogEntity row = new AuditLogEntity();
        row.setUserId(userId);
        row.setActor(actor);
        row.setAction(action);
        row.setResourceType(RESOURCE_DOCUMENT);
        row.setResourceId(resourceId);
        row.setAgentRunId(runId);
        row.setPendingActionId(pendingId);
        row.setDetail(detail);
        auditLogMapper.insert(row);
        log.info("audit user_id={} actor={} action={} resource_id={} run_id={}", userId, actor, action, resourceId, runId);
    }

    private static void requireTokenFormat(String token) {
        if (token == null || !TOKEN_PATTERN.matcher(token).matches()) {
            throw ApiException.notFound("待确认操作不存在");
        }
    }

    private static String describe(Long documentId, String filename) {
        return filename == null
                ? "重新摄入失败文档 #" + documentId
                : "重新摄入失败文档《" + filename + "》(#" + documentId + ")";
    }

    private static OffsetDateTime now() {
        return OffsetDateTime.now(ZoneOffset.UTC);
    }

    private record ConfirmOutcome(
            AgentPendingActionEntity action,
            DocumentEntity document,
            Long outboxEventId,
            boolean replayed,
            ApiException error
    ) {
        static ConfirmOutcome replay(AgentPendingActionEntity action) {
            return new ConfirmOutcome(action, null, null, true, null);
        }

        static ConfirmOutcome error(ApiException error) {
            return new ConfirmOutcome(null, null, null, false, error);
        }
    }
}
