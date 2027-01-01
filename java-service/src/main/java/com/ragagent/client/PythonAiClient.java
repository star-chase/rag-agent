package com.ragagent.client;

import com.ragagent.common.ApiException;
import com.ragagent.config.RagProperties;
import com.ragagent.dto.InternalAiDtos.ContextualizeRequest;
import com.ragagent.dto.InternalAiDtos.ContextualizeResponse;
import com.ragagent.dto.InternalAiDtos.HistoryTurn;
import com.ragagent.dto.InternalAiDtos.IngestRequest;
import com.ragagent.dto.InternalAiDtos.IngestResponse;
import com.ragagent.dto.InternalAiDtos.InternalHealthResponse;
import com.ragagent.dto.InternalAiDtos.RagAskRequest;
import com.ragagent.dto.InternalAiDtos.RagAskResponse;
import com.ragagent.dto.InternalAiDtos.RagSearchRequest;
import com.ragagent.dto.InternalAiDtos.RagSearchResponse;
import com.ragagent.security.RequestIdFilter;
import io.github.resilience4j.circuitbreaker.CircuitBreaker;
import io.github.resilience4j.circuitbreaker.CircuitBreakerConfig;
import io.github.resilience4j.circuitbreaker.CircuitBreakerConfig.SlidingWindowType;
import io.github.resilience4j.circuitbreaker.CircuitBreakerRegistry;
import io.github.resilience4j.micrometer.tagged.TaggedCircuitBreakerMetrics;
import io.micrometer.core.instrument.MeterRegistry;
import java.time.Duration;
import java.util.List;
import java.util.concurrent.TimeUnit;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.slf4j.MDC;
import org.springframework.beans.factory.ObjectProvider;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.core.ParameterizedTypeReference;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.http.codec.ServerSentEvent;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestClient;
import org.springframework.web.client.RestClientException;
import org.springframework.web.client.RestClientResponseException;
import org.springframework.web.reactive.function.client.WebClient;
import reactor.core.publisher.Flux;

/**
 * Python AI / 模型计算服务客户端：
 * - 同步调用使用 RestClient（健康检查、文档摄入调度、多轮指代补全、非流式问答、MCP 代理）；
 * - 流式 SSE 问答使用 WebClient 非阻塞逐帧消费，避免整包缓冲；
 * - 对同步检索/问答/指代补全挂载 Resilience4j 熔断器，下游雪崩时快速失败保护 Tomcat 线程池（404 越权响应不触发熔断）。
 */
@Component
public class PythonAiClient {

    public static final String INTERNAL_TOKEN_HEADER = "X-Internal-Token";
    private static final ParameterizedTypeReference<ServerSentEvent<String>> SSE_TYPE =
            new ParameterizedTypeReference<>() {};

    private static final Logger log = LoggerFactory.getLogger(PythonAiClient.class);

    private final RestClient restClient;
    private final WebClient webClient;
    private final String internalToken;
    private final CircuitBreaker circuitBreaker;

    public PythonAiClient(
            RestClient restClient,
            WebClient webClient,
            RagProperties properties
    ) {
        this(restClient, webClient, properties, (MeterRegistry) null);
    }

    @Autowired
    public PythonAiClient(
            @Qualifier("pythonRestClient") RestClient restClient,
            @Qualifier("pythonWebClient") WebClient webClient,
            RagProperties properties,
            ObjectProvider<MeterRegistry> meterRegistryProvider
    ) {
        this(
                restClient,
                webClient,
                properties,
                meterRegistryProvider == null ? null : meterRegistryProvider.getIfAvailable()
        );
    }

    PythonAiClient(
            RestClient restClient,
            WebClient webClient,
            RagProperties properties,
            MeterRegistry meterRegistry
    ) {
        this.restClient = restClient;
        this.webClient = webClient;
        this.internalToken = properties.getAi().getInternalToken();
        CircuitBreakerConfig cfg = CircuitBreakerConfig.custom()
                .slidingWindowType(SlidingWindowType.COUNT_BASED)
                .slidingWindowSize(10)
                .minimumNumberOfCalls(5)
                .failureRateThreshold(50.0f)
                .waitDurationInOpenState(Duration.ofSeconds(20))
                .permittedNumberOfCallsInHalfOpenState(3)
                .automaticTransitionFromOpenToHalfOpenEnabled(true)
                .build();
        CircuitBreakerRegistry registry = CircuitBreakerRegistry.of(cfg);
        this.circuitBreaker = registry.circuitBreaker("python-ai");
        this.circuitBreaker.getEventPublisher().onStateTransition(ev ->
                log.warn("Python AI circuit breaker transition: {}", ev.getStateTransition()));
        if (meterRegistry != null) {
            TaggedCircuitBreakerMetrics.ofCircuitBreakerRegistry(registry).bindTo(meterRegistry);
        }
    }

    public CircuitBreaker.State circuitState() {
        return circuitBreaker.getState();
    }

    public void resetCircuitBreaker() {
        circuitBreaker.reset();
    }

    public InternalHealthResponse health() {
        return restClient.get()
                .uri("/internal/v1/health")
                .headers(this::applyInternalHeaders)
                .retrieve()
                .body(InternalHealthResponse.class);
    }

    public IngestResponse triggerIngest(Long documentId, Long userId, Boolean sync) {
        return triggerIngest(documentId, userId, sync, null);
    }

    public IngestResponse triggerIngest(Long documentId, Long userId, Boolean sync, String eventKey) {
        try {
            return restClient.post()
                    .uri("/internal/v1/ingest/documents/{docId}", documentId)
                    .contentType(MediaType.APPLICATION_JSON)
                    .headers(this::applyInternalHeaders)
                    .body(new IngestRequest(userId, sync, eventKey))
                    .retrieve()
                    .body(IngestResponse.class);
        } catch (RestClientException ex) {
            log.error("Failed to trigger Python ingest for doc_id={}: {}", documentId, ex.getMessage());
            throw ApiException.badGateway("AI 文档摄入服务调用失败");
        }
    }

    public ContextualizeResponse contextualize(String question, List<HistoryTurn> history) {
        if (!circuitBreaker.tryAcquirePermission()) {
            log.warn("Python AI circuit OPEN, contextualize degraded to history fingerprint");
            return new ContextualizeResponse(true, null);
        }
        long start = System.nanoTime();
        try {
            ContextualizeResponse resp = restClient.post()
                    .uri("/internal/v1/rag/contextualize")
                    .contentType(MediaType.APPLICATION_JSON)
                    .headers(this::applyInternalHeaders)
                    .body(new ContextualizeRequest(question, history))
                    .retrieve()
                    .body(ContextualizeResponse.class);
            circuitBreaker.onSuccess(System.nanoTime() - start, TimeUnit.NANOSECONDS);
            return resp != null ? resp : new ContextualizeResponse(true, null);
        } catch (RestClientException ex) {
            circuitBreaker.onError(System.nanoTime() - start, TimeUnit.NANOSECONDS, ex);
            log.warn("Python contextualize failed, fallback to history fingerprint: {}", ex.getMessage());
            return new ContextualizeResponse(true, null);
        }
    }

    public RagAskResponse ask(RagAskRequest request) {
        if (!circuitBreaker.tryAcquirePermission()) {
            throw new ApiException(HttpStatus.SERVICE_UNAVAILABLE, "AI 服务熔断保护中，请稍后重试");
        }
        long start = System.nanoTime();
        try {
            RagAskResponse resp = restClient.post()
                    .uri("/internal/v1/rag/ask")
                    .contentType(MediaType.APPLICATION_JSON)
                    .headers(this::applyInternalHeaders)
                    .body(request)
                    .retrieve()
                    .body(RagAskResponse.class);
            if (resp == null) {
                ApiException err = ApiException.badGateway("AI 模型服务返回空响应");
                circuitBreaker.onError(System.nanoTime() - start, TimeUnit.NANOSECONDS, err);
                throw err;
            }
            circuitBreaker.onSuccess(System.nanoTime() - start, TimeUnit.NANOSECONDS);
            return resp;
        } catch (ApiException ex) {
            throw ex;
        } catch (RestClientResponseException ex) {
            if (ex.getStatusCode().value() == 404) {
                circuitBreaker.releasePermission();
                throw ApiException.notFound("知识库不存在");
            }
            if (ex.getStatusCode().is5xxServerError()) {
                circuitBreaker.onError(System.nanoTime() - start, TimeUnit.NANOSECONDS, ex);
            } else {
                circuitBreaker.releasePermission();
            }
            log.error("Python RAG ask failed for kb_id={}: HTTP {}", request.kbId(), ex.getStatusCode().value());
            throw ApiException.badGateway("AI 模型计算服务暂时不可用");
        } catch (RestClientException ex) {
            circuitBreaker.onError(System.nanoTime() - start, TimeUnit.NANOSECONDS, ex);
            log.error("Python RAG ask failed for kb_id={}: {}", request.kbId(), ex.getMessage());
            throw ApiException.badGateway("AI 模型计算服务暂时不可用");
        }
    }

    /** 纯检索：Python 负责混合检索 + 精排，不调用 LLM；越权由 Python 侧再次按 user_id 校验（404）。 */
    public RagSearchResponse search(RagSearchRequest request) {
        if (!circuitBreaker.tryAcquirePermission()) {
            throw new ApiException(HttpStatus.SERVICE_UNAVAILABLE, "AI 检索服务熔断保护中，请稍后重试");
        }
        long start = System.nanoTime();
        try {
            RagSearchResponse resp = restClient.post()
                    .uri("/internal/v1/rag/search")
                    .contentType(MediaType.APPLICATION_JSON)
                    .headers(this::applyInternalHeaders)
                    .body(request)
                    .retrieve()
                    .body(RagSearchResponse.class);
            if (resp == null) {
                ApiException err = ApiException.badGateway("AI 检索服务返回空响应");
                circuitBreaker.onError(System.nanoTime() - start, TimeUnit.NANOSECONDS, err);
                throw err;
            }
            circuitBreaker.onSuccess(System.nanoTime() - start, TimeUnit.NANOSECONDS);
            return resp;
        } catch (ApiException ex) {
            throw ex;
        } catch (RestClientResponseException ex) {
            if (ex.getStatusCode().value() == 404) {
                circuitBreaker.releasePermission();
                throw ApiException.notFound("知识库不存在");
            }
            if (ex.getStatusCode().is5xxServerError()) {
                circuitBreaker.onError(System.nanoTime() - start, TimeUnit.NANOSECONDS, ex);
            } else {
                circuitBreaker.releasePermission();
            }
            log.error("Python RAG search failed for kb_id={}: HTTP {}", request.kbId(), ex.getStatusCode().value());
            throw ApiException.badGateway("AI 检索服务暂时不可用");
        } catch (RestClientException ex) {
            circuitBreaker.onError(System.nanoTime() - start, TimeUnit.NANOSECONDS, ex);
            log.error("Python RAG search failed for kb_id={}: {}", request.kbId(), ex.getMessage());
            throw ApiException.badGateway("AI 检索服务暂时不可用");
        }
    }

    public Flux<ServerSentEvent<String>> askStream(RagAskRequest request) {
        String requestId = MDC.get(RequestIdFilter.MDC_KEY);
        return webClient.post()
                .uri("/internal/v1/rag/ask-stream")
                .contentType(MediaType.APPLICATION_JSON)
                .accept(MediaType.TEXT_EVENT_STREAM)
                .headers(headers -> {
                    if (internalToken != null && !internalToken.isBlank()) {
                        headers.set(INTERNAL_TOKEN_HEADER, internalToken);
                    }
                    if (requestId != null && !requestId.isBlank()) {
                        headers.set(RequestIdFilter.HEADER_NAME, requestId);
                    }
                })
                .bodyValue(request)
                .retrieve()
                .bodyToFlux(SSE_TYPE);
    }

    public ResponseEntity<byte[]> forwardMcp(byte[] rawBody, String authorizationHeader, String contentType) {
        try {
            return restClient.post()
                    .uri("/mcp")
                    .headers(headers -> {
                        if (authorizationHeader != null && !authorizationHeader.isBlank()) {
                            headers.set(HttpHeaders.AUTHORIZATION, authorizationHeader);
                        }
                        if (contentType != null && !contentType.isBlank()) {
                            headers.set(HttpHeaders.CONTENT_TYPE, contentType);
                        } else {
                            headers.setContentType(MediaType.APPLICATION_JSON);
                        }
                        String requestId = MDC.get(RequestIdFilter.MDC_KEY);
                        if (requestId != null && !requestId.isBlank()) {
                            headers.set(RequestIdFilter.HEADER_NAME, requestId);
                        }
                    })
                    .body(rawBody != null ? rawBody : new byte[0])
                    .retrieve()
                    .toEntity(byte[].class);
        } catch (RestClientResponseException ex) {
            HttpHeaders filtered = new HttpHeaders();
            if (ex.getResponseHeaders() != null) {
                if (ex.getResponseHeaders().getContentType() != null) {
                    filtered.setContentType(ex.getResponseHeaders().getContentType());
                }
                String mcpVersion = ex.getResponseHeaders().getFirst("MCP-Protocol-Version");
                if (mcpVersion != null) {
                    filtered.set("MCP-Protocol-Version", mcpVersion);
                }
                String wwwAuth = ex.getResponseHeaders().getFirst(HttpHeaders.WWW_AUTHENTICATE);
                if (wwwAuth != null) {
                    filtered.set(HttpHeaders.WWW_AUTHENTICATE, wwwAuth);
                }
            }
            return ResponseEntity.status(ex.getStatusCode()).headers(filtered).body(ex.getResponseBodyAsByteArray());
        } catch (RestClientException ex) {
            log.error("MCP proxy failed: {}", ex.getMessage());
            throw ApiException.badGateway("MCP 上游服务不可用");
        }
    }

    private void applyInternalHeaders(HttpHeaders headers) {
        if (internalToken != null && !internalToken.isBlank()) {
            headers.set(INTERNAL_TOKEN_HEADER, internalToken);
        }
        String requestId = MDC.get(RequestIdFilter.MDC_KEY);
        if (requestId != null && !requestId.isBlank()) {
            headers.set(RequestIdFilter.HEADER_NAME, requestId);
        }
    }
}
