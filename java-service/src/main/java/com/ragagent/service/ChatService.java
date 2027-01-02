package com.ragagent.service;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.ragagent.client.PythonAiClient;
import com.ragagent.common.ApiException;
import com.ragagent.config.RagProperties;
import com.ragagent.dto.ChatDtos.AskResponse;
import com.ragagent.dto.ChatDtos.ConversationCreateRequest;
import com.ragagent.dto.ChatDtos.ConversationOut;
import com.ragagent.dto.ChatDtos.MessageOut;
import com.ragagent.dto.InternalAiDtos.HistoryTurn;
import com.ragagent.dto.InternalAiDtos.RagAskRequest;
import com.ragagent.dto.InternalAiDtos.RagAskResponse;
import com.ragagent.dto.InternalAiDtos.StageTimingsMs;
import com.ragagent.dto.InternalAiDtos.TokenUsageMeta;
import com.ragagent.entity.ConversationEntity;
import com.ragagent.entity.MessageEntity;
import com.ragagent.entity.QaTraceEntity;
import com.ragagent.entity.UserEntity;
import com.ragagent.governance.GuardrailService;
import com.ragagent.governance.GuardrailService.InputInspection;
import com.ragagent.governance.GuardrailService.OutputInspection;
import com.ragagent.governance.TokenBudgetService;
import com.ragagent.governance.TokenBudgetService.BudgetDecision;
import com.ragagent.mapper.ConversationMapper;
import com.ragagent.mapper.MessageMapper;
import com.ragagent.observability.QaTraceService;
import com.ragagent.observability.RagMetrics;
import com.ragagent.security.RequestIdFilter;
import com.ragagent.service.QaCacheService.CacheLookupResult;
import com.ragagent.service.QaCacheService.CachedAnswer;
import jakarta.servlet.http.HttpServletResponse;
import java.io.IOException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.slf4j.MDC;
import org.springframework.beans.factory.ObjectProvider;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.codec.ServerSentEvent;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.transaction.support.TransactionTemplate;
import org.springframework.web.servlet.mvc.method.annotation.SseEmitter;
import reactor.core.Disposable;
import reactor.core.Disposables;
import reactor.core.scheduler.Schedulers;

/**
 * 对话与问答编排服务：
 * - 负责会话归属校验、历史读取、Redis 限流、多轮隔离缓存、以及两段短事务 SSE 流式透传；
 * - 流式生成期间零数据库连接占用（使用 TransactionTemplate 隔离段 1 / 段 2 短事务）；
 * - 透传 X-Request-Id 至 Reactor 异步线程，并在段 2 短事务内同步沉淀全链路 qa_traces 与 Prometheus 指标。
 */
@Service
public class ChatService {

    private static final Logger log = LoggerFactory.getLogger(ChatService.class);
    private static final int CONVERSATION_LIST_LIMIT = 50;
    private static final int HISTORY_LIMIT = 10;
    private static final TypeReference<Map<String, Object>> MAP_TYPE = new TypeReference<>() {};
    private static final TypeReference<List<Map<String, Object>>> LIST_MAP_TYPE = new TypeReference<>() {};

    private final ConversationMapper conversationMapper;
    private final MessageMapper messageMapper;
    private final KnowledgeBaseService knowledgeBaseService;
    private final RateLimitService rateLimitService;
    private final QaCacheService qaCacheService;
    private final PythonAiClient pythonAiClient;
    private final TransactionTemplate transactionTemplate;
    private final ObjectMapper objectMapper;
    private final long streamTimeoutMs;
    private final QaTraceService qaTraceService;
    private final RagMetrics ragMetrics;
    private final TokenBudgetService tokenBudgetService;
    private final GuardrailService guardrailService;

    /** 兼容单测直接构造（无观测/治理组件）。 */
    public ChatService(
            ConversationMapper conversationMapper,
            MessageMapper messageMapper,
            KnowledgeBaseService knowledgeBaseService,
            RateLimitService rateLimitService,
            QaCacheService qaCacheService,
            PythonAiClient pythonAiClient,
            TransactionTemplate transactionTemplate,
            ObjectMapper objectMapper,
            RagProperties properties
    ) {
        this(
                conversationMapper,
                messageMapper,
                knowledgeBaseService,
                rateLimitService,
                qaCacheService,
                pythonAiClient,
                transactionTemplate,
                objectMapper,
                properties,
                (QaTraceService) null,
                (RagMetrics) null,
                null,
                null
        );
    }

    @Autowired
    public ChatService(
            ConversationMapper conversationMapper,
            MessageMapper messageMapper,
            KnowledgeBaseService knowledgeBaseService,
            RateLimitService rateLimitService,
            QaCacheService qaCacheService,
            PythonAiClient pythonAiClient,
            TransactionTemplate transactionTemplate,
            ObjectMapper objectMapper,
            RagProperties properties,
            ObjectProvider<QaTraceService> qaTraceServiceProvider,
            ObjectProvider<RagMetrics> ragMetricsProvider,
            ObjectProvider<TokenBudgetService> tokenBudgetServiceProvider,
            ObjectProvider<GuardrailService> guardrailServiceProvider
    ) {
        this(
                conversationMapper,
                messageMapper,
                knowledgeBaseService,
                rateLimitService,
                qaCacheService,
                pythonAiClient,
                transactionTemplate,
                objectMapper,
                properties,
                qaTraceServiceProvider == null ? null : qaTraceServiceProvider.getIfAvailable(),
                ragMetricsProvider == null ? null : ragMetricsProvider.getIfAvailable(),
                tokenBudgetServiceProvider == null ? null : tokenBudgetServiceProvider.getIfAvailable(),
                guardrailServiceProvider == null ? null : guardrailServiceProvider.getIfAvailable()
        );
    }

    ChatService(
            ConversationMapper conversationMapper,
            MessageMapper messageMapper,
            KnowledgeBaseService knowledgeBaseService,
            RateLimitService rateLimitService,
            QaCacheService qaCacheService,
            PythonAiClient pythonAiClient,
            TransactionTemplate transactionTemplate,
            ObjectMapper objectMapper,
            RagProperties properties,
            QaTraceService qaTraceService,
            RagMetrics ragMetrics,
            TokenBudgetService tokenBudgetService,
            GuardrailService guardrailService
    ) {
        this.conversationMapper = conversationMapper;
        this.messageMapper = messageMapper;
        this.knowledgeBaseService = knowledgeBaseService;
        this.rateLimitService = rateLimitService;
        this.qaCacheService = qaCacheService;
        this.pythonAiClient = pythonAiClient;
        this.transactionTemplate = transactionTemplate;
        this.objectMapper = objectMapper;
        this.streamTimeoutMs = properties.getAi().getStreamTimeoutSeconds() * 1000L;
        this.qaTraceService = qaTraceService;
        this.ragMetrics = ragMetrics;
        this.tokenBudgetService = tokenBudgetService;
        this.guardrailService = guardrailService;
    }

    @Transactional
    public ConversationOut createConversation(UserEntity user, ConversationCreateRequest request) {
        knowledgeBaseService.requireOwned(request.knowledgeBaseId(), user.getId());
        ConversationEntity conv = new ConversationEntity();
        conv.setUserId(user.getId());
        conv.setKnowledgeBaseId(request.knowledgeBaseId());
        conv.setTitle(request.resolvedTitle());
        conversationMapper.insert(conv);
        return ConversationOut.from(conv);
    }

    public List<ConversationOut> listConversations(Long userId) {
        List<ConversationEntity> rows = conversationMapper.findRecentByUserId(userId, CONVERSATION_LIST_LIMIT);
        return rows.stream().map(ConversationOut::from).toList();
    }

    public ConversationEntity requireOwnedConversation(Long convId, Long userId) {
        ConversationEntity conv = conversationMapper.selectOne(
                new LambdaQueryWrapper<ConversationEntity>()
                        .eq(ConversationEntity::getId, convId)
                        .eq(ConversationEntity::getUserId, userId)
        );
        if (conv == null) {
            throw ApiException.notFound("会话不存在");
        }
        return conv;
    }

    public List<MessageOut> listMessages(Long convId, Long userId) {
        ConversationEntity conv = requireOwnedConversation(convId, userId);
        return loadMessages(conv.getId()).stream().map(MessageOut::from).toList();
    }

    @Transactional
    public void deleteConversation(Long convId, Long userId) {
        ConversationEntity conv = requireOwnedConversation(convId, userId);
        conversationMapper.deleteById(conv.getId());
    }

    public AskResponse ask(UserEntity user, Long convId, String question) {
        return ask(user, convId, question, null);
    }

    public AskResponse ask(UserEntity user, Long convId, String question, HttpServletResponse response) {
        long t0 = System.nanoTime();
        String requestId = currentRequestId();
        rateLimitService.checkRateLimit(user.getId());
        BudgetDecision budget = evaluateBudget(user.getId(), response);
        InputInspection inputCheck = enforceGuardrailInput(question);
        String sanitizedQuestion = inputCheck.sanitizedQuestion();

        // 短事务：校验会话与知识库归属 + 仅读取最近 10 条历史
        PreparedAsk prepared = prepareAskContext(user.getId(), convId);
        long tCache = System.nanoTime();
        CacheLookupResult lookup = qaCacheService.lookupOrResolve(prepared.kbId(), sanitizedQuestion, prepared.history());
        recordStage("cache_lookup", millisSince(tCache));

        Optional<CachedAnswer> cachedOpt = lookup.cachedAnswer();
        if (cachedOpt.isPresent()) {
            recordCache("hit");
            CachedAnswer cached = cachedOpt.get();
            Long msgId = transactionTemplate.execute(status -> {
                saveMessage(prepared.convId(), "user", question, null);
                return saveMessage(prepared.convId(), "assistant", cached.answer(), cached.sources()).getId();
            });
            long totalMs = millisSince(t0);
            OutputInspection outCheck = inspectGuardrailOutput(cached.answer(), cached.sources().size());
            recordRagTrace(
                    requestId, user.getId(), prepared.convId(), msgId, prepared.kbId(),
                    sanitizedQuestion, null, cached.sources(), cached.answer(),
                    null, "cache", false, true, false, false,
                    null, null, (int) totalMs, null,
                    GuardrailService.mergeFlags(inputCheck.flags(), outCheck.flags()),
                    outCheck.citationValid()
            );
            recordQaOutcome("cached", false, totalMs);
            return new AskResponse(cached.answer(), cached.sources(), true);
        }
        recordCache("miss");

        // 调用 Python AI 服务（此阶段不持有任何 DB 连接；外发文本已完成 PII 脱敏）
        RagAskResponse aiResp = pythonAiClient.ask(new RagAskRequest(
                prepared.kbId(),
                user.getId(),
                sanitizedQuestion,
                lookup.retrievalQuery(),
                prepared.history(),
                null,
                budget.modelTier().wireValue()
        ));
        List<Map<String, Object>> sources = aiResp.sources() != null ? aiResp.sources() : List.of();

        // 短事务持久化本轮消息
        Long msgId = transactionTemplate.execute(status -> {
            saveMessage(prepared.convId(), "user", question, null);
            return saveMessage(prepared.convId(), "assistant", aiResp.answer(), sources).getId();
        });
        qaCacheService.setAll(lookup.cacheKeysToWrite(), aiResp.answer(), sources);

        long totalMs = millisSince(t0);
        OutputInspection outCheck = aiResp.refused()
                ? new OutputInspection(true, List.of())
                : inspectGuardrailOutput(aiResp.answer(), sources.size());
        recordRagTrace(
                requestId, user.getId(), prepared.convId(), msgId, prepared.kbId(),
                sanitizedQuestion, aiResp.rewrittenQuery(), sources, aiResp.answer(),
                aiResp.model(), aiResp.modelTarget(), aiResp.fallbackUsed(), false, aiResp.refused(),
                aiResp.rerankFallback(), aiResp.usage(), aiResp.timingsMs(), (int) totalMs,
                null,
                GuardrailService.mergeFlags(inputCheck.flags(), outCheck.flags()),
                outCheck.citationValid()
        );
        recordBudgetTokens(user.getId(), aiResp.usage());
        recordStageMetrics(aiResp.timingsMs(), null, totalMs);
        recordTokens(aiResp.model(), aiResp.usage());
        recordQaOutcome(aiResp.refused() ? "refused" : "ok", false, totalMs);
        return new AskResponse(aiResp.answer(), sources, false);
    }

    public SseEmitter askStream(UserEntity user, Long convId, String question) {
        return askStream(user, convId, question, null);
    }

    public SseEmitter askStream(UserEntity user, Long convId, String question, HttpServletResponse response) {
        long t0 = System.nanoTime();
        String requestId = currentRequestId();
        rateLimitService.checkRateLimit(user.getId());
        BudgetDecision budget = evaluateBudget(user.getId(), response);
        InputInspection inputCheck = enforceGuardrailInput(question);
        String sanitizedQuestion = inputCheck.sanitizedQuestion();

        // 段 1 前置短事务：校验会话与知识库归属 + 仅读取最近 10 条历史
        PreparedAsk prepared = prepareAskContext(user.getId(), convId);
        long tCache = System.nanoTime();
        CacheLookupResult lookup = qaCacheService.lookupOrResolve(prepared.kbId(), sanitizedQuestion, prepared.history());
        recordStage("cache_lookup", millisSince(tCache));

        SseEmitter emitter = createEmitter();

        // 命中热点缓存：短事务落库后直接下发三段 SSE，无需请求 Python 模型层
        Optional<CachedAnswer> cachedOpt = lookup.cachedAnswer();
        if (cachedOpt.isPresent()) {
            recordCache("hit");
            CachedAnswer cached = cachedOpt.get();
            Long msgId = transactionTemplate.execute(status -> {
                saveMessage(prepared.convId(), "user", question, null);
                MessageEntity assistant = saveMessage(prepared.convId(), "assistant", cached.answer(), cached.sources());
                return assistant.getId();
            });
            long totalMs = millisSince(t0);
            OutputInspection outCheck = inspectGuardrailOutput(cached.answer(), cached.sources().size());
            recordRagTrace(
                    requestId, user.getId(), prepared.convId(), msgId, prepared.kbId(),
                    sanitizedQuestion, null, cached.sources(), cached.answer(),
                    null, "cache", false, true, false, false,
                    null, null, (int) totalMs, null,
                    GuardrailService.mergeFlags(inputCheck.flags(), outCheck.flags()),
                    outCheck.citationValid()
            );
            recordQaOutcome("cached", true, totalMs);
            try {
                sendSseQuietly(emitter, Map.of("type", "sources", "sources", cached.sources()));
                sendSseQuietly(emitter, Map.of("type", "delta", "text", cached.answer()));
                Map<String, Object> done = new LinkedHashMap<>();
                done.put("type", "done");
                done.put("message_id", msgId);
                done.put("cached", true);
                done.put("request_id", requestId);
                done.put("citation_valid", outCheck.citationValid());
                sendSseQuietly(emitter, done);
            } finally {
                completeQuietly(emitter);
            }
            return emitter;
        }
        recordCache("miss");

        // 段 1 落库 user 消息并立即提交，释放 HikariCP 数据库连接
        transactionTemplate.executeWithoutResult(status -> saveMessage(prepared.convId(), "user", question, null));

        // 零 DB 占用流式透传阶段
        AtomicBoolean closed = new AtomicBoolean(false);
        AtomicBoolean completedNormally = new AtomicBoolean(false);
        AtomicLong firstDeltaNanos = new AtomicLong(-1L);
        AtomicReference<List<Map<String, Object>>> sourcesRef = new AtomicReference<>(List.of());
        StringBuilder fullAnswer = new StringBuilder();
        Disposable.Swap upstreamSubscription = Disposables.swap();

        Runnable cancelUpstream = () -> {
            closed.set(true);
            upstreamSubscription.dispose();
        };
        emitter.onCompletion(cancelUpstream);
        emitter.onTimeout(() -> {
            cancelUpstream.run();
            completeQuietly(emitter);
        });
        emitter.onError(ex -> cancelUpstream.run());

        RagAskRequest aiRequest = new RagAskRequest(
                prepared.kbId(),
                user.getId(),
                sanitizedQuestion,
                lookup.retrievalQuery(),
                prepared.history(),
                null,
                budget.modelTier().wireValue()
        );

        Disposable subscription = pythonAiClient.askStream(aiRequest)
                .publishOn(Schedulers.boundedElastic())
                .subscribe(
                        sse -> withMdc(requestId, () -> handleUpstreamEvent(
                                sse,
                                emitter,
                                closed,
                                completedNormally,
                                cancelUpstream,
                                requestId,
                                user.getId(),
                                prepared.kbId(),
                                prepared.convId(),
                                sanitizedQuestion,
                                inputCheck.flags(),
                                t0,
                                firstDeltaNanos,
                                lookup.cacheKeysToWrite(),
                                sourcesRef,
                                fullAnswer
                        )),
                        err -> withMdc(requestId, () -> {
                            log.error("Upstream AI stream error for conv_id={}: {}", prepared.convId(), err.getMessage());
                            recordQaOutcome("error", true, millisSince(t0));
                            if (closed.compareAndSet(false, true)) {
                                try {
                                    sendSseQuietly(emitter, Map.of("type", "error", "detail", "生成回答时出错"));
                                } finally {
                                    completeQuietly(emitter);
                                }
                            }
                        }),
                        () -> {
                            if (!completedNormally.get() && closed.compareAndSet(false, true)) {
                                completeQuietly(emitter);
                            }
                        }
                );
        upstreamSubscription.update(subscription);

        return emitter;
    }

    private void handleUpstreamEvent(
            ServerSentEvent<String> sse,
            SseEmitter emitter,
            AtomicBoolean closed,
            AtomicBoolean completedNormally,
            Runnable cancelUpstream,
            String requestId,
            Long userId,
            Long kbId,
            Long convId,
            String sanitizedQuestion,
            List<Map<String, Object>> inputFlags,
            long startedNanos,
            AtomicLong firstDeltaNanos,
            List<String> cacheKeys,
            AtomicReference<List<Map<String, Object>>> sourcesRef,
            StringBuilder fullAnswer
    ) {
        if (closed.get()) {
            return;
        }
        String raw = sse.data();
        if (raw == null || raw.isBlank()) {
            return;
        }
        Map<String, Object> payload;
        try {
            payload = objectMapper.readValue(raw, MAP_TYPE);
        } catch (Exception ex) {
            log.debug("Skip unparsable SSE payload: {}", raw);
            return;
        }
        String type = String.valueOf(payload.getOrDefault("type", ""));
        switch (type) {
            case "sources" -> {
                List<Map<String, Object>> sources = extractSources(payload.get("sources"));
                sourcesRef.set(sources);
                if (!sendSseQuietly(emitter, Map.of("type", "sources", "sources", sources))) {
                    cancelUpstream.run();
                    completeQuietly(emitter);
                }
            }
            case "delta" -> {
                String text = payload.get("text") != null ? String.valueOf(payload.get("text")) : "";
                if (!text.isEmpty()) {
                    firstDeltaNanos.compareAndSet(-1L, System.nanoTime());
                    fullAnswer.append(text);
                    if (!sendSseQuietly(emitter, Map.of("type", "delta", "text", text))) {
                        cancelUpstream.run();
                        completeQuietly(emitter);
                    }
                }
            }
            case "done" -> {
                if (!closed.compareAndSet(false, true)) {
                    return;
                }
                completedNormally.set(true);
                String answer = fullAnswer.toString();
                List<Map<String, Object>> sources = sourcesRef.get();
                try {
                    // 段 2 短事务：流式完成后新开短事务写入 assistant 消息并提交
                    Long msgId = transactionTemplate.execute(status -> {
                        MessageEntity assistant = saveMessage(convId, "assistant", answer, sources);
                        return assistant.getId();
                    });
                    qaCacheService.setAll(cacheKeys, answer, sources);

                    long totalMs = millisSince(startedNanos);
                    long firstDelta = firstDeltaNanos.get();
                    Integer javaTtftMs = firstDelta > 0
                            ? (int) TimeUnit.NANOSECONDS.toMillis(firstDelta - startedNanos)
                            : null;
                    boolean refused = Boolean.TRUE.equals(payload.get("refused"));
                    boolean fallbackUsed = Boolean.TRUE.equals(payload.get("fallback_used"));
                    boolean rerankFallback = Boolean.TRUE.equals(payload.get("rerank_fallback"));
                    String model = strOrNull(payload.get("model"));
                    String modelTarget = strOrNull(payload.get("model_target"));
                    String rewrittenQuery = strOrNull(payload.get("rewritten_query"));
                    TokenUsageMeta usage = parseUsageMeta(payload.get("usage"));
                    StageTimingsMs timings = parseTimingsMs(payload.get("timings_ms"));

                    OutputInspection outCheck = refused
                            ? new OutputInspection(true, List.of())
                            : inspectGuardrailOutput(answer, sources.size());

                    recordRagTrace(
                            requestId, userId, convId, msgId, kbId,
                            sanitizedQuestion, rewrittenQuery, sources, answer,
                            model, modelTarget, fallbackUsed, false, refused, rerankFallback,
                            usage, timings, (int) totalMs, javaTtftMs,
                            GuardrailService.mergeFlags(inputFlags, outCheck.flags()),
                            outCheck.citationValid()
                    );
                    recordBudgetTokens(userId, usage);
                    recordStageMetrics(timings, javaTtftMs, totalMs);
                    recordTokens(model, usage);
                    recordQaOutcome(refused ? "refused" : "ok", true, totalMs);

                    Map<String, Object> done = new LinkedHashMap<>();
                    done.put("type", "done");
                    done.put("message_id", msgId);
                    done.put("cached", false);
                    done.put("request_id", requestId);
                    done.put("citation_valid", outCheck.citationValid());
                    if (model != null) {
                        done.put("model", model);
                    }
                    if (fallbackUsed) {
                        done.put("fallback_used", true);
                    }
                    sendSseQuietly(emitter, done);
                } catch (RuntimeException ex) {
                    log.error("Failed to persist assistant message for conv_id={}: {}", convId, ex.getMessage(), ex);
                    recordQaOutcome("error", true, millisSince(startedNanos));
                    sendSseQuietly(emitter, Map.of("type", "error", "detail", "保存回答失败"));
                } finally {
                    completeQuietly(emitter);
                }
            }
            case "error" -> {
                if (closed.compareAndSet(false, true)) {
                    completedNormally.set(true);
                    recordQaOutcome("error", true, millisSince(startedNanos));
                    String detail = payload.get("detail") != null
                            ? String.valueOf(payload.get("detail"))
                            : "生成回答时出错";
                    try {
                        sendSseQuietly(emitter, Map.of("type", "error", "detail", detail));
                    } finally {
                        completeQuietly(emitter);
                    }
                }
            }
            default -> log.debug("Ignore unknown SSE event type: {}", type);
        }
    }

    private BudgetDecision evaluateBudget(Long userId, HttpServletResponse response) {
        if (tokenBudgetService == null) {
            return BudgetDecision.unlimited();
        }
        BudgetDecision decision = tokenBudgetService.evaluateAndEnforce(userId);
        if (response != null) {
            if (decision.warning()) {
                response.setHeader(TokenBudgetService.HEADER_BUDGET_WARNING, "true");
            }
            if (decision.degraded()) {
                response.setHeader(TokenBudgetService.HEADER_BUDGET_DEGRADED, "true");
            }
        }
        return decision;
    }

    private void recordBudgetTokens(Long userId, TokenUsageMeta usage) {
        if (tokenBudgetService != null && usage != null) {
            tokenBudgetService.recordTokens(userId, usage.totalTokens());
        }
    }

    private InputInspection enforceGuardrailInput(String question) {
        if (guardrailService == null) {
            return new InputInspection(question, List.of(), false, false);
        }
        return guardrailService.enforceInput(question);
    }

    private OutputInspection inspectGuardrailOutput(String answer, int sourceCount) {
        if (guardrailService == null) {
            return new OutputInspection(true, List.of());
        }
        return guardrailService.inspectOutput(answer, sourceCount);
    }

    private void recordRagTrace(
            String requestId,
            Long userId,
            Long convId,
            Long msgId,
            Long kbId,
            String question,
            String rewrittenQuery,
            List<Map<String, Object>> sources,
            String answer,
            String model,
            String modelTarget,
            boolean fallbackUsed,
            boolean cached,
            boolean refused,
            boolean rerankFallback,
            TokenUsageMeta usage,
            StageTimingsMs timings,
            Integer totalMs,
            Integer observedTtftMs,
            List<Map<String, Object>> guardrailFlags,
            Boolean citationValid
    ) {
        if (qaTraceService == null) {
            return;
        }
        QaTraceEntity trace = new QaTraceEntity();
        trace.setRequestId(requestId);
        trace.setUserId(userId);
        trace.setConversationId(convId);
        trace.setMessageId(msgId);
        trace.setKnowledgeBaseId(kbId);
        trace.setPath(QaTraceEntity.PATH_RAG);
        trace.setQuestion(question);
        trace.setRewrittenQuery(rewrittenQuery);
        trace.setRetrievedChunks(sources);
        trace.setAnswerPreview(QaTraceService.preview(answer));
        trace.setModel(model);
        trace.setModelTarget(modelTarget);
        trace.setFallbackUsed(fallbackUsed);
        trace.setCached(cached);
        trace.setRefused(refused);
        trace.setRerankFallback(rerankFallback);
        if (usage != null) {
            trace.setPromptTokens(usage.promptTokens());
            trace.setCompletionTokens(usage.completionTokens());
            trace.setTotalTokens(usage.totalTokens());
        }
        if (timings != null) {
            trace.setRetrievalMs(timings.retrievalMs());
            trace.setRerankMs(timings.rerankMs());
            trace.setTtftMs(observedTtftMs != null ? observedTtftMs : timings.ttftMs());
        } else {
            trace.setTtftMs(observedTtftMs);
        }
        trace.setTotalMs(totalMs);
        trace.setGuardrailFlags(guardrailFlags);
        trace.setCitationValid(citationValid);
        qaTraceService.recordQuietly(trace);
    }

    private void recordStageMetrics(StageTimingsMs timings, Integer observedTtftMs, long totalMs) {
        if (ragMetrics == null) {
            return;
        }
        if (timings != null) {
            if (timings.retrievalMs() != null) {
                ragMetrics.recordStageDurationMs("retrieval", QaTraceEntity.PATH_RAG, timings.retrievalMs().longValue());
            }
            if (timings.rerankMs() != null) {
                ragMetrics.recordStageDurationMs("rerank", QaTraceEntity.PATH_RAG, timings.rerankMs().longValue());
            }
            if (timings.llmMs() != null) {
                ragMetrics.recordStageDurationMs("llm_total", QaTraceEntity.PATH_RAG, timings.llmMs().longValue());
            }
            Integer ttft = observedTtftMs != null ? observedTtftMs : timings.ttftMs();
            if (ttft != null) {
                ragMetrics.recordStageDurationMs("llm_ttft", QaTraceEntity.PATH_RAG, ttft.longValue());
            }
        } else if (observedTtftMs != null) {
            ragMetrics.recordStageDurationMs("llm_ttft", QaTraceEntity.PATH_RAG, observedTtftMs.longValue());
        }
        ragMetrics.recordStageDurationMs("end_to_end", QaTraceEntity.PATH_RAG, totalMs);
    }

    private void recordStage(String stage, long ms) {
        if (ragMetrics != null) {
            ragMetrics.recordStageDurationMs(stage, QaTraceEntity.PATH_RAG, ms);
        }
    }

    private void recordCache(String result) {
        if (ragMetrics != null) {
            ragMetrics.recordCacheResult(result);
        }
    }

    private void recordTokens(String model, TokenUsageMeta usage) {
        if (ragMetrics != null && usage != null) {
            ragMetrics.recordTokens(QaTraceEntity.PATH_RAG, model, usage.promptTokens(), usage.completionTokens());
        }
    }

    private void recordQaOutcome(String outcome, boolean stream, long totalMs) {
        if (ragMetrics != null) {
            ragMetrics.recordQaRequest(QaTraceEntity.PATH_RAG, outcome, stream);
            ragMetrics.recordStageDurationMs("end_to_end", QaTraceEntity.PATH_RAG, totalMs);
        }
    }

    private static void withMdc(String requestId, Runnable task) {
        String previous = MDC.get(RequestIdFilter.MDC_KEY);
        if (requestId != null) {
            MDC.put(RequestIdFilter.MDC_KEY, requestId);
        }
        try {
            task.run();
        } finally {
            if (previous != null) {
                MDC.put(RequestIdFilter.MDC_KEY, previous);
            } else {
                MDC.remove(RequestIdFilter.MDC_KEY);
            }
        }
    }

    private static String currentRequestId() {
        String rid = MDC.get(RequestIdFilter.MDC_KEY);
        return (rid == null || rid.isBlank()) ? "-" : rid;
    }

    private static long millisSince(long startNanos) {
        return Math.max(0L, TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - startNanos));
    }

    private static String strOrNull(Object val) {
        if (val == null) {
            return null;
        }
        String s = String.valueOf(val);
        return s.isBlank() ? null : s;
    }

    private static Integer intOrNull(Object val) {
        if (val instanceof Number n) {
            return n.intValue();
        }
        return null;
    }

    @SuppressWarnings("unchecked")
    private static TokenUsageMeta parseUsageMeta(Object raw) {
        if (!(raw instanceof Map<?, ?> m)) {
            return null;
        }
        Integer p = intOrNull(m.get("prompt_tokens"));
        Integer c = intOrNull(m.get("completion_tokens"));
        Integer t = intOrNull(m.get("total_tokens"));
        if (p == null && c == null && t == null) {
            return null;
        }
        return new TokenUsageMeta(p, c, t);
    }

    @SuppressWarnings("unchecked")
    private static StageTimingsMs parseTimingsMs(Object raw) {
        if (!(raw instanceof Map<?, ?> m)) {
            return null;
        }
        return new StageTimingsMs(
                intOrNull(m.get("retrieval_ms")),
                intOrNull(m.get("rerank_ms")),
                intOrNull(m.get("ttft_ms")),
                intOrNull(m.get("llm_ms")),
                intOrNull(m.get("total_ms"))
        );
    }

    private PreparedAsk prepareAskContext(Long userId, Long convId) {
        PreparedAsk result = transactionTemplate.execute(status -> {
            ConversationEntity conv = requireOwnedConversation(convId, userId);
            knowledgeBaseService.requireOwned(conv.getKnowledgeBaseId(), userId);
            List<HistoryTurn> history = loadRecentHistory(conv.getId(), HISTORY_LIMIT);
            return new PreparedAsk(conv.getId(), conv.getKnowledgeBaseId(), history);
        });
        if (result == null) {
            throw ApiException.notFound("会话不存在");
        }
        return result;
    }

    private List<HistoryTurn> loadRecentHistory(Long convId, int limit) {
        List<MessageEntity> recentDesc = messageMapper.findRecentHistoryByConversationId(convId, limit);
        if (recentDesc == null || recentDesc.isEmpty()) {
            return List.of();
        }
        List<HistoryTurn> history = new ArrayList<>(recentDesc.size());
        for (int i = recentDesc.size() - 1; i >= 0; i--) {
            MessageEntity m = recentDesc.get(i);
            String safeContent = guardrailService != null
                    ? guardrailService.redactForEgress(m.getContent())
                    : m.getContent();
            history.add(new HistoryTurn(m.getRole(), safeContent));
        }
        return history;
    }

    private List<MessageEntity> loadMessages(Long convId) {
        return messageMapper.selectList(
                new LambdaQueryWrapper<MessageEntity>()
                        .eq(MessageEntity::getConversationId, convId)
                        .orderByAsc(MessageEntity::getId)
        );
    }

    private MessageEntity saveMessage(
            Long convId,
            String role,
            String content,
            List<Map<String, Object>> sources
    ) {
        MessageEntity msg = new MessageEntity();
        msg.setConversationId(convId);
        msg.setRole(role);
        msg.setContent(content);
        msg.setSources(sources);
        messageMapper.insert(msg);
        return msg;
    }

    private List<Map<String, Object>> extractSources(Object rawSources) {
        if (rawSources == null) {
            return List.of();
        }
        try {
            return objectMapper.convertValue(rawSources, LIST_MAP_TYPE);
        } catch (IllegalArgumentException ex) {
            return List.of();
        }
    }

    SseEmitter createEmitter() {
        return new SseEmitter(streamTimeoutMs);
    }

    private boolean sendSseQuietly(SseEmitter emitter, Map<String, Object> event) {
        try {
            emitter.send(SseEmitter.event().data(event));
            return true;
        } catch (IOException | IllegalStateException ex) {
            log.debug("Client SSE send stopped: {}", ex.getMessage());
            return false;
        }
    }

    private void completeQuietly(SseEmitter emitter) {
        try {
            emitter.complete();
        } catch (Exception ex) {
            log.debug("Client SSE complete ignored: {}", ex.getMessage());
        }
    }

    private record PreparedAsk(Long convId, Long kbId, List<HistoryTurn> history) {
    }
}
