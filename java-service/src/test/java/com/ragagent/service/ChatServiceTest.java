package com.ragagent.service;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyInt;
import static org.mockito.ArgumentMatchers.anyList;
import static org.mockito.ArgumentMatchers.anyLong;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.ragagent.client.PythonAiClient;
import com.ragagent.config.RagProperties;
import com.ragagent.entity.ConversationEntity;
import com.ragagent.entity.KnowledgeBaseEntity;
import com.ragagent.entity.MessageEntity;
import com.ragagent.entity.UserEntity;
import com.ragagent.mapper.ConversationMapper;
import com.ragagent.mapper.MessageMapper;
import com.ragagent.service.QaCacheService.CacheLookupResult;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Optional;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.http.codec.ServerSentEvent;
import org.springframework.transaction.TransactionStatus;
import org.springframework.transaction.support.TransactionCallback;
import org.springframework.transaction.support.TransactionTemplate;
import org.springframework.web.servlet.mvc.method.annotation.SseEmitter;
import reactor.core.publisher.Flux;
import reactor.core.publisher.Sinks;

class ChatServiceTest {

    private ConversationMapper conversationMapper;
    private MessageMapper messageMapper;
    private KnowledgeBaseService knowledgeBaseService;
    private RateLimitService rateLimitService;
    private QaCacheService qaCacheService;
    private PythonAiClient pythonAiClient;
    private TransactionTemplate transactionTemplate;
    private ObjectMapper objectMapper;
    private RagProperties properties;
    private UserEntity user;

    @BeforeEach
    void setUp() {
        conversationMapper = mock(ConversationMapper.class);
        messageMapper = mock(MessageMapper.class);
        knowledgeBaseService = mock(KnowledgeBaseService.class);
        rateLimitService = mock(RateLimitService.class);
        qaCacheService = mock(QaCacheService.class);
        pythonAiClient = mock(PythonAiClient.class);
        objectMapper = new ObjectMapper();
        properties = new RagProperties();

        user = new UserEntity();
        user.setId(1L);

        ConversationEntity conv = new ConversationEntity();
        conv.setId(10L);
        conv.setUserId(1L);
        conv.setKnowledgeBaseId(20L);
        when(conversationMapper.selectOne(any())).thenReturn(conv);

        KnowledgeBaseEntity kb = new KnowledgeBaseEntity();
        kb.setId(20L);
        kb.setOwnerId(1L);
        when(knowledgeBaseService.requireOwned(20L, 1L)).thenReturn(kb);
        when(messageMapper.findRecentHistoryByConversationId(anyLong(), anyInt())).thenReturn(List.of());
        when(qaCacheService.lookupOrResolve(anyLong(), anyString(), anyList()))
                .thenReturn(new CacheLookupResult(Optional.empty(), "测试问题", List.of("qa:20:abc")));

        transactionTemplate = new TransactionTemplate() {
            @Override
            public <T> T execute(TransactionCallback<T> action) {
                return action.doInTransaction(mock(TransactionStatus.class));
            }
        };
    }

    @Test
    void askStreamCompletesAndEmitsErrorWhenAssistantPersistenceFails() throws InterruptedException {
        AtomicInteger insertCalls = new AtomicInteger(0);
        when(messageMapper.insert(any(MessageEntity.class))).thenAnswer(inv -> {
            MessageEntity msg = inv.getArgument(0);
            if (insertCalls.incrementAndGet() == 1) {
                msg.setId(100L);
                return 1;
            }
            throw new RuntimeException("DB unavailable during assistant persistence");
        });

        Flux<ServerSentEvent<String>> upstream = Flux.just(
                ServerSentEvent.builder("{\"type\":\"sources\",\"sources\":[]}").build(),
                ServerSentEvent.builder("{\"type\":\"delta\",\"text\":\"测试回答\"}").build(),
                ServerSentEvent.builder("{\"type\":\"done\",\"refused\":false}").build()
        );
        when(pythonAiClient.askStream(any())).thenReturn(upstream);

        RecordingSseEmitter emitter = new RecordingSseEmitter(-1);
        ChatService service = new ChatService(
                conversationMapper,
                messageMapper,
                knowledgeBaseService,
                rateLimitService,
                qaCacheService,
                pythonAiClient,
                transactionTemplate,
                objectMapper,
                properties
        ) {
            @Override
            SseEmitter createEmitter() {
                return emitter;
            }
        };

        service.askStream(user, 10L, "测试问题");

        assertThat(emitter.completedLatch.await(3, TimeUnit.SECONDS))
                .as("SSE emitter must complete even when assistant DB persistence fails")
                .isTrue();
        assertThat(emitter.sentPayloads).anyMatch(s -> s.contains("\"type\":\"error\"") && s.contains("保存回答失败"));
        verify(qaCacheService, never()).setAll(anyList(), anyString(), anyList());
    }

    @Test
    void askStreamCancelsUpstreamSubscriptionWhenClientDisconnectsOnDelta() throws InterruptedException {
        when(messageMapper.insert(any(MessageEntity.class))).thenAnswer(inv -> {
            MessageEntity msg = inv.getArgument(0);
            msg.setId(100L);
            return 1;
        });

        Sinks.Many<ServerSentEvent<String>> sink = Sinks.many().unicast().onBackpressureBuffer();
        CountDownLatch cancelLatch = new CountDownLatch(1);
        AtomicBoolean cancelled = new AtomicBoolean(false);
        Flux<ServerSentEvent<String>> upstream = sink.asFlux().doOnCancel(() -> {
            cancelled.set(true);
            cancelLatch.countDown();
        });
        when(pythonAiClient.askStream(any())).thenReturn(upstream);

        // 第 1 次 send (sources) 成功，第 2 次 send (delta) 抛出 IOException 模拟客户端断开
        RecordingSseEmitter emitter = new RecordingSseEmitter(2);
        ChatService service = new ChatService(
                conversationMapper,
                messageMapper,
                knowledgeBaseService,
                rateLimitService,
                qaCacheService,
                pythonAiClient,
                transactionTemplate,
                objectMapper,
                properties
        ) {
            @Override
            SseEmitter createEmitter() {
                return emitter;
            }
        };

        service.askStream(user, 10L, "测试问题");

        sink.tryEmitNext(ServerSentEvent.builder("{\"type\":\"sources\",\"sources\":[]}").build());
        sink.tryEmitNext(ServerSentEvent.builder("{\"type\":\"delta\",\"text\":\"第一段\"}").build());

        assertThat(cancelLatch.await(3, TimeUnit.SECONDS))
                .as("Upstream Python SSE subscription must be disposed immediately when client write fails")
                .isTrue();
        assertThat(cancelled.get()).isTrue();
        assertThat(emitter.completedLatch.await(3, TimeUnit.SECONDS)).isTrue();

        // 断开后即便上游尝试再发 done，也不会落库 assistant 消息
        sink.tryEmitNext(ServerSentEvent.builder("{\"type\":\"done\",\"refused\":false}").build());
        verify(qaCacheService, never()).setAll(anyList(), anyString(), anyList());
    }

    @Test
    void askStreamCancelsUpstreamSubscriptionWhenClientDisconnectsOnSources() throws InterruptedException {
        when(messageMapper.insert(any(MessageEntity.class))).thenAnswer(inv -> {
            MessageEntity msg = inv.getArgument(0);
            msg.setId(100L);
            return 1;
        });

        Sinks.Many<ServerSentEvent<String>> sink = Sinks.many().unicast().onBackpressureBuffer();
        CountDownLatch cancelLatch = new CountDownLatch(1);
        Flux<ServerSentEvent<String>> upstream = sink.asFlux().doOnCancel(cancelLatch::countDown);
        when(pythonAiClient.askStream(any())).thenReturn(upstream);

        // 第 1 次 send (sources) 即抛出 IOException
        RecordingSseEmitter emitter = new RecordingSseEmitter(1);
        ChatService service = new ChatService(
                conversationMapper,
                messageMapper,
                knowledgeBaseService,
                rateLimitService,
                qaCacheService,
                pythonAiClient,
                transactionTemplate,
                objectMapper,
                properties
        ) {
            @Override
            SseEmitter createEmitter() {
                return emitter;
            }
        };

        service.askStream(user, 10L, "测试问题");
        sink.tryEmitNext(ServerSentEvent.builder("{\"type\":\"sources\",\"sources\":[]}").build());

        assertThat(cancelLatch.await(3, TimeUnit.SECONDS))
                .as("Upstream subscription must be cancelled when sources send fails")
                .isTrue();
        assertThat(emitter.completedLatch.await(3, TimeUnit.SECONDS)).isTrue();
    }

    @Test
    void askStreamEmitsErrorAndCompletesWhenUpstreamFluxErrors() throws InterruptedException {
        when(messageMapper.insert(any(MessageEntity.class))).thenAnswer(inv -> {
            MessageEntity msg = inv.getArgument(0);
            msg.setId(100L);
            return 1;
        });

        Flux<ServerSentEvent<String>> upstream = Flux.concat(
                Flux.just(ServerSentEvent.builder("{\"type\":\"sources\",\"sources\":[]}").build()),
                Flux.error(new RuntimeException("upstream connection reset"))
        );
        when(pythonAiClient.askStream(any())).thenReturn(upstream);

        RecordingSseEmitter emitter = new RecordingSseEmitter(-1);
        ChatService service = new ChatService(
                conversationMapper,
                messageMapper,
                knowledgeBaseService,
                rateLimitService,
                qaCacheService,
                pythonAiClient,
                transactionTemplate,
                objectMapper,
                properties
        ) {
            @Override
            SseEmitter createEmitter() {
                return emitter;
            }
        };

        service.askStream(user, 10L, "测试问题");

        assertThat(emitter.completedLatch.await(3, TimeUnit.SECONDS)).isTrue();
        assertThat(emitter.sentPayloads).anyMatch(s -> s.contains("\"type\":\"error\"") && s.contains("生成回答时出错"));
        verify(qaCacheService, never()).setAll(anyList(), anyString(), anyList());
        // 仅写入 1 条 user 消息，未写入残缺 assistant 消息
        verify(messageMapper).insert(any(MessageEntity.class));
    }

    @Test
    void askStreamForwardsUpstreamErrorEventAndDoesNotPersistAssistant() throws InterruptedException {
        when(messageMapper.insert(any(MessageEntity.class))).thenAnswer(inv -> {
            MessageEntity msg = inv.getArgument(0);
            msg.setId(100L);
            return 1;
        });

        Flux<ServerSentEvent<String>> upstream = Flux.just(
                ServerSentEvent.builder("{\"type\":\"sources\",\"sources\":[]}").build(),
                ServerSentEvent.builder("{\"type\":\"error\",\"detail\":\"上游模型限流\"}").build()
        );
        when(pythonAiClient.askStream(any())).thenReturn(upstream);

        RecordingSseEmitter emitter = new RecordingSseEmitter(-1);
        ChatService service = new ChatService(
                conversationMapper,
                messageMapper,
                knowledgeBaseService,
                rateLimitService,
                qaCacheService,
                pythonAiClient,
                transactionTemplate,
                objectMapper,
                properties
        ) {
            @Override
            SseEmitter createEmitter() {
                return emitter;
            }
        };

        service.askStream(user, 10L, "测试问题");

        assertThat(emitter.completedLatch.await(3, TimeUnit.SECONDS)).isTrue();
        assertThat(emitter.sentPayloads).anyMatch(s -> s.contains("\"type\":\"error\"") && s.contains("上游模型限流"));
        verify(qaCacheService, never()).setAll(anyList(), anyString(), anyList());
        verify(messageMapper).insert(any(MessageEntity.class));
    }

    @Test
    void askStreamCompletesQuietlyWhenUpstreamEndsWithoutDoneEvent() throws InterruptedException {
        when(messageMapper.insert(any(MessageEntity.class))).thenAnswer(inv -> {
            MessageEntity msg = inv.getArgument(0);
            msg.setId(100L);
            return 1;
        });

        Flux<ServerSentEvent<String>> upstream = Flux.just(
                ServerSentEvent.builder("{\"type\":\"sources\",\"sources\":[]}").build(),
                ServerSentEvent.builder("{\"type\":\"delta\",\"text\":\"截断输出\"}").build()
        );
        when(pythonAiClient.askStream(any())).thenReturn(upstream);

        RecordingSseEmitter emitter = new RecordingSseEmitter(-1);
        ChatService service = new ChatService(
                conversationMapper,
                messageMapper,
                knowledgeBaseService,
                rateLimitService,
                qaCacheService,
                pythonAiClient,
                transactionTemplate,
                objectMapper,
                properties
        ) {
            @Override
            SseEmitter createEmitter() {
                return emitter;
            }
        };

        service.askStream(user, 10L, "测试问题");

        assertThat(emitter.completedLatch.await(3, TimeUnit.SECONDS)).isTrue();
        verify(qaCacheService, never()).setAll(anyList(), anyString(), anyList());
        verify(messageMapper).insert(any(MessageEntity.class));
    }

    private static final class RecordingSseEmitter extends SseEmitter {
        private final int failOnSendAttempt;
        private final AtomicInteger sendCount = new AtomicInteger(0);
        private final List<String> sentPayloads = Collections.synchronizedList(new ArrayList<>());
        private final CountDownLatch completedLatch = new CountDownLatch(1);
        private final ObjectMapper mapper = new ObjectMapper();

        RecordingSseEmitter(int failOnSendAttempt) {
            super(10_000L);
            this.failOnSendAttempt = failOnSendAttempt;
        }

        @Override
        public void send(SseEventBuilder builder) throws IOException {
            int attempt = sendCount.incrementAndGet();
            if (failOnSendAttempt > 0 && attempt == failOnSendAttempt) {
                throw new IOException("Broken pipe");
            }
            for (DataWithMediaType item : builder.build()) {
                Object data = item.getData();
                if (data instanceof String s) {
                    sentPayloads.add(s);
                } else {
                    sentPayloads.add(mapper.writeValueAsString(data));
                }
            }
        }

        @Override
        public synchronized void complete() {
            completedLatch.countDown();
            super.complete();
        }
    }
}
