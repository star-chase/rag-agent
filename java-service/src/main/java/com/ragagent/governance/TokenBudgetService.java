package com.ragagent.governance;

import com.ragagent.agent.llm.LlmCallOptions.ModelTier;
import com.ragagent.common.ApiException;
import com.ragagent.config.AgentProperties;
import com.ragagent.config.RagProperties;
import com.ragagent.config.RagProperties.Budget;
import com.ragagent.dto.ObservabilityDtos.BudgetSummaryOut;
import com.ragagent.entity.QaTraceEntity;
import com.ragagent.mapper.AgentRunMapper;
import com.ragagent.mapper.QaTraceMapper;
import com.ragagent.observability.RagMetrics;
import java.time.Duration;
import java.time.LocalDate;
import java.time.OffsetDateTime;
import java.time.ZoneId;
import java.time.format.DateTimeFormatter;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Service;

/**
 * RAG + Agent 统一每日 Token 预算与分级降级管控服务：
 * <ul>
 *   <li>热路径读 Redis 日计数 {@code budget:tokens:{userId}:{yyyyMMdd}}，缓存缺失或 Redis 降级时回落 DB 当日聚合；</li>
 *   <li>支持三级动作：&lt;80% 正常主模型、80%-100% 告警头（X-Budget-Warning）、>=100% 按配置拒流（429）或自动降级至 FAST 轻量模型（超硬限再 429）。</li>
 * </ul>
 */
@Service
public class TokenBudgetService {

    public static final String HEADER_BUDGET_WARNING = "X-Budget-Warning";
    public static final String HEADER_BUDGET_DEGRADED = "X-Budget-Degraded";

    private static final Logger log = LoggerFactory.getLogger(TokenBudgetService.class);
    private static final DateTimeFormatter DAY_FMT = DateTimeFormatter.BASIC_ISO_DATE;
    private static final Duration COUNTER_TTL = Duration.ofHours(36);

    private final QaTraceMapper qaTraceMapper;
    private final AgentRunMapper agentRunMapper;
    private final StringRedisTemplate redisTemplate;
    private final RagProperties ragProperties;
    private final AgentProperties agentProperties;
    private final RagMetrics ragMetrics;

    public TokenBudgetService(
            QaTraceMapper qaTraceMapper,
            AgentRunMapper agentRunMapper,
            StringRedisTemplate redisTemplate,
            RagProperties ragProperties,
            AgentProperties agentProperties,
            RagMetrics ragMetrics
    ) {
        this.qaTraceMapper = qaTraceMapper;
        this.agentRunMapper = agentRunMapper;
        this.redisTemplate = redisTemplate;
        this.ragProperties = ragProperties;
        this.agentProperties = agentProperties;
        this.ragMetrics = ragMetrics;
    }

    public record BudgetDecision(
            String status,
            ModelTier modelTier,
            boolean warning,
            boolean degraded,
            long usedTokens,
            long dailyLimit
    ) {
        public static BudgetDecision unlimited() {
            return new BudgetDecision("normal", ModelTier.PRIMARY, false, false, 0, 0);
        }
    }

    public long resolveEffectiveDailyLimit() {
        long unified = ragProperties.getBudget().getDailyTokenLimit();
        if (unified > 0) {
            return unified;
        }
        return Math.max(0L, agentProperties.getDailyTokenLimit());
    }

    /** 检查并执行当前用户当日 Token 预算策略；硬超限时抛出 HTTP 429。 */
    public BudgetDecision evaluateAndEnforce(Long userId) {
        long limit = resolveEffectiveDailyLimit();
        if (limit <= 0) {
            return BudgetDecision.unlimited();
        }
        long used = loadTodayUsedTokens(userId);
        Budget cfg = ragProperties.getBudget();
        double warnRatio = Math.max(0.0, Math.min(1.0, cfg.getWarnRatio()));
        long warnThreshold = Math.round(limit * warnRatio);

        if (used >= limit) {
            if ("degrade".equalsIgnoreCase(cfg.getExceedAction())) {
                double hardRatio = Math.max(1.0, cfg.getHardLimitRatio());
                long hardLimit = Math.max(limit, Math.round(limit * hardRatio));
                if (used < hardLimit) {
                    ragMetrics.recordBudgetEvent("degrade");
                    log.warn("User {} exceeded soft token budget ({}/{}), degrading to FAST tier (hardLimit={})",
                            userId, used, limit, hardLimit);
                    return new BudgetDecision("degraded", ModelTier.FAST, true, true, used, limit);
                }
            }
            ragMetrics.recordBudgetEvent("reject_429");
            throw new ApiException(HttpStatus.TOO_MANY_REQUESTS, "今日模型调用额度已用完，请明天再试");
        }

        if (used >= warnThreshold) {
            ragMetrics.recordBudgetEvent("warn_80");
            log.info("User {} reached token budget warning threshold ({}/{})", userId, used, limit);
            return new BudgetDecision("warn", ModelTier.PRIMARY, true, false, used, limit);
        }
        return new BudgetDecision("normal", ModelTier.PRIMARY, false, false, used, limit);
    }

    /** 问答完成后增量同步 Redis 日计数（仅在 Key 已存在时增量，避免冷启动覆盖真实 DB 累计值）。 */
    public void recordTokens(Long userId, Integer totalTokens) {
        if (userId == null || totalTokens == null || totalTokens <= 0) {
            return;
        }
        String key = dailyRedisKey(userId);
        try {
            String existing = redisTemplate.opsForValue().get(key);
            if (existing != null) {
                redisTemplate.opsForValue().increment(key, totalTokens.longValue());
                redisTemplate.expire(key, COUNTER_TTL);
            }
        } catch (Exception ex) {
            log.debug("Budget redis increment skipped for user {}: {}", userId, ex.getMessage());
        }
    }

    /** 返回当前用户当日消耗、配额状态与预估成本（元）。 */
    public BudgetSummaryOut getSummary(Long userId) {
        OffsetDateTime since = startOfToday();
        long ragTokens = qaTraceMapper.sumTotalTokensByPathSince(userId, QaTraceEntity.PATH_RAG, since);
        long traceAgentTokens = qaTraceMapper.sumTotalTokensByPathSince(userId, QaTraceEntity.PATH_AGENT, since);
        long legacyAgentTokens = agentRunMapper.sumTotalTokensSince(userId, since);
        long agentTokens = Math.max(traceAgentTokens, legacyAgentTokens);
        long usedTokens = ragTokens + agentTokens;

        long promptTokens = qaTraceMapper.sumPromptTokensSince(userId, since);
        long completionTokens = qaTraceMapper.sumCompletionTokensSince(userId, since);
        Budget cfg = ragProperties.getBudget();
        double cost = (promptTokens / 1_000_000.0) * cfg.getInputPricePerMillionCny()
                + (completionTokens / 1_000_000.0) * cfg.getOutputPricePerMillionCny();
        double roundedCost = Math.round(cost * 10000.0) / 10000.0;

        long limit = resolveEffectiveDailyLimit();
        double ratio = limit > 0 ? Math.round((usedTokens * 10000.0) / limit) / 10000.0 : 0.0;
        String status = computeStatus(usedTokens, limit, cfg);
        return new BudgetSummaryOut(
                usedTokens,
                ragTokens,
                agentTokens,
                limit,
                ratio,
                status,
                cfg.getExceedAction(),
                roundedCost
        );
    }

    private long loadTodayUsedTokens(Long userId) {
        String key = dailyRedisKey(userId);
        try {
            String raw = redisTemplate.opsForValue().get(key);
            if (raw != null && !raw.isBlank()) {
                return Long.parseLong(raw.trim());
            }
        } catch (Exception ex) {
            log.debug("Budget redis read degraded for user {}: {}", userId, ex.getMessage());
        }

        OffsetDateTime since = startOfToday();
        long ragTokens = qaTraceMapper.sumTotalTokensByPathSince(userId, QaTraceEntity.PATH_RAG, since);
        long traceAgentTokens = qaTraceMapper.sumTotalTokensByPathSince(userId, QaTraceEntity.PATH_AGENT, since);
        long legacyAgentTokens = agentRunMapper.sumTotalTokensSince(userId, since);
        long total = ragTokens + Math.max(traceAgentTokens, legacyAgentTokens);

        try {
            redisTemplate.opsForValue().set(key, String.valueOf(total), COUNTER_TTL);
        } catch (Exception ex) {
            log.debug("Budget redis seed skipped for user {}: {}", userId, ex.getMessage());
        }
        return total;
    }

    private static String computeStatus(long used, long limit, Budget cfg) {
        if (limit <= 0) {
            return "normal";
        }
        if (used >= limit) {
            if ("degrade".equalsIgnoreCase(cfg.getExceedAction())) {
                long hardLimit = Math.max(limit, Math.round(limit * Math.max(1.0, cfg.getHardLimitRatio())));
                return used < hardLimit ? "degraded" : "exhausted";
            }
            return "exhausted";
        }
        return used >= Math.round(limit * Math.max(0.0, Math.min(1.0, cfg.getWarnRatio()))) ? "warn" : "normal";
    }

    private static String dailyRedisKey(Long userId) {
        return "budget:tokens:" + userId + ":" + LocalDate.now().format(DAY_FMT);
    }

    private static OffsetDateTime startOfToday() {
        return LocalDate.now().atStartOfDay(ZoneId.systemDefault()).toOffsetDateTime();
    }
}
