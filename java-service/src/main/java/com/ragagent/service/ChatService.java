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
import com.ragagent.entity.ConversationEntity;
import com.ragagent.entity.MessageEntity;
import com.ragagent.entity.UserEntity;
import com.ragagent.mapper.ConversationMapper;
import com.ragagent.mapper.MessageMapper;
import com.ragagent.service.QaCacheService.CacheLookupResult;
import com.ragagent.service.QaCacheService.CachedAnswer;
import java.io.IOException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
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
 * - 流式生成期间零数据库连接占用（使用 TransactionTemplate 隔离段 1 / 段 2 短事务）。
 */
@Service
public class ChatService {

    private static final Logger log = LoggerFactory.getLogger(ChatService.class);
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
        this.conversationMapper = conversationMapper;
        this.messageMapper = messageMapper;
        this.knowledgeBaseService = knowledgeBaseService;
        this.rateLimitService = rateLimitService;
        this.qaCacheService = qaCacheService;
        this.pythonAiClient = pythonAiClient;
        this.transactionTemplate = transactionTemplate;
        this.objectMapper = objectMapper;
        this.streamTimeoutMs = properties.getAi().getStreamTimeoutSeconds() * 1000L;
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
        List<ConversationEntity> rows = conversationMapper.selectList(
                new LambdaQueryWrapper<ConversationEntity>()
                        .eq(ConversationEntity::getUserId, userId)
                        .orderByDesc(ConversationEntity::getId)
                        .last("LIMIT 50")
        );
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
        rateLimitService.checkRateLimit(user.getId());

        // 短事务：校验会话与知识库归属 + 仅读取最近 10 条历史
        PreparedAsk prepared = prepareAskContext(user.getId(), convId);
        CacheLookupResult lookup = qaCacheService.lookupOrResolve(prepared.kbId(), question, prepared.history());

        Optional<CachedAnswer> cachedOpt = lookup.cachedAnswer();
        if (cachedOpt.isPresent()) {
            CachedAnswer cached = cachedOpt.get();
            transactionTemplate.executeWithoutResult(status -> {
                saveMessage(prepared.convId(), "user", question, null);
                saveMessage(prepared.convId(), "assistant", cached.answer(), cached.sources());
            });
            return new AskResponse(cached.answer(), cached.sources(), true);
        }

        // 调用 Python AI 服务（此阶段不持有任何 DB 连接）
        RagAskResponse aiResp = pythonAiClient.ask(new RagAskRequest(
                prepared.kbId(),
                user.getId(),
                question,
                lookup.retrievalQuery(),
                prepared.history(),
                null
        ));
        List<Map<String, Object>> sources = aiResp.sources() != null ? aiResp.sources() : List.of();

        // 短事务持久化本轮消息
        transactionTemplate.executeWithoutResult(status -> {
            saveMessage(prepared.convId(), "user", question, null);
            saveMessage(prepared.convId(), "assistant", aiResp.answer(), sources);
        });
        qaCacheService.setAll(lookup.cacheKeysToWrite(), aiResp.answer(), sources);
        return new AskResponse(aiResp.answer(), sources, false);
    }

    public SseEmitter askStream(UserEntity user, Long convId, String question) {
        rateLimitService.checkRateLimit(user.getId());

        // 段 1 前置短事务：校验会话与知识库归属 + 仅读取最近 10 条历史
        PreparedAsk prepared = prepareAskContext(user.getId(), convId);
        CacheLookupResult lookup = qaCacheService.lookupOrResolve(prepared.kbId(), question, prepared.history());

        SseEmitter emitter = createEmitter();

        // 命中热点缓存：短事务落库后直接下发三段 SSE，无需请求 Python 模型层
        Optional<CachedAnswer> cachedOpt = lookup.cachedAnswer();
        if (cachedOpt.isPresent()) {
            CachedAnswer cached = cachedOpt.get();
            Long msgId = transactionTemplate.execute(status -> {
                saveMessage(prepared.convId(), "user", question, null);
                MessageEntity assistant = saveMessage(prepared.convId(), "assistant", cached.answer(), cached.sources());
                return assistant.getId();
            });
            try {
                sendSseQuietly(emitter, Map.of("type", "sources", "sources", cached.sources()));
                sendSseQuietly(emitter, Map.of("type", "delta", "text", cached.answer()));
                Map<String, Object> done = new LinkedHashMap<>();
                done.put("type", "done");
                done.put("message_id", msgId);
                done.put("cached", true);
                sendSseQuietly(emitter, done);
            } finally {
                completeQuietly(emitter);
            }
            return emitter;
        }

        // 段 1 落库 user 消息并立即提交，释放 HikariCP 数据库连接
        transactionTemplate.executeWithoutResult(status -> saveMessage(prepared.convId(), "user", question, null));

        // 零 DB 占用流式透传阶段
        AtomicBoolean closed = new AtomicBoolean(false);
        AtomicBoolean completedNormally = new AtomicBoolean(false);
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
                question,
                lookup.retrievalQuery(),
                prepared.history(),
                null
        );

        Disposable subscription = pythonAiClient.askStream(aiRequest)
                .publishOn(Schedulers.boundedElastic())
                .subscribe(
                        sse -> handleUpstreamEvent(
                                sse,
                                emitter,
                                closed,
                                completedNormally,
                                cancelUpstream,
                                prepared.convId(),
                                lookup.cacheKeysToWrite(),
                                sourcesRef,
                                fullAnswer
                        ),
                        err -> {
                            log.error("Upstream AI stream error for conv_id={}: {}", prepared.convId(), err.getMessage());
                            if (closed.compareAndSet(false, true)) {
                                try {
                                    sendSseQuietly(emitter, Map.of("type", "error", "detail", "生成回答时出错"));
                                } finally {
                                    completeQuietly(emitter);
                                }
                            }
                        },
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
            Long convId,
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
                    Map<String, Object> done = new LinkedHashMap<>();
                    done.put("type", "done");
                    done.put("message_id", msgId);
                    done.put("cached", false);
                    sendSseQuietly(emitter, done);
                } catch (RuntimeException ex) {
                    log.error("Failed to persist assistant message for conv_id={}: {}", convId, ex.getMessage(), ex);
                    sendSseQuietly(emitter, Map.of("type", "error", "detail", "保存回答失败"));
                } finally {
                    completeQuietly(emitter);
                }
            }
            case "error" -> {
                if (closed.compareAndSet(false, true)) {
                    completedNormally.set(true);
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
        List<MessageEntity> recentDesc = messageMapper.selectList(
                new LambdaQueryWrapper<MessageEntity>()
                        .select(MessageEntity::getId, MessageEntity::getRole, MessageEntity::getContent)
                        .eq(MessageEntity::getConversationId, convId)
                        .orderByDesc(MessageEntity::getId)
                        .last("LIMIT " + limit)
        );
        List<HistoryTurn> history = new ArrayList<>(recentDesc.size());
        for (int i = recentDesc.size() - 1; i >= 0; i--) {
            MessageEntity m = recentDesc.get(i);
            history.add(new HistoryTurn(m.getRole(), m.getContent()));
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
