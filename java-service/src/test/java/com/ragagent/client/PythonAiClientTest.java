package com.ragagent.client;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.PropertyNamingStrategies;
import com.ragagent.common.ApiException;
import com.ragagent.config.HttpClientConfig;
import com.ragagent.config.RagProperties;
import com.ragagent.dto.InternalAiDtos.IngestResponse;
import com.ragagent.dto.InternalAiDtos.RagAskRequest;
import com.ragagent.dto.InternalAiDtos.RagAskResponse;
import com.ragagent.security.RequestIdFilter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.List;
import okhttp3.mockwebserver.MockResponse;
import okhttp3.mockwebserver.MockWebServer;
import okhttp3.mockwebserver.RecordedRequest;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.slf4j.MDC;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.http.codec.ServerSentEvent;
import org.springframework.http.codec.json.Jackson2JsonDecoder;
import org.springframework.http.codec.json.Jackson2JsonEncoder;
import org.springframework.http.converter.json.MappingJackson2HttpMessageConverter;
import org.springframework.web.client.RestClient;
import org.springframework.web.reactive.function.client.ExchangeStrategies;
import org.springframework.web.reactive.function.client.WebClient;

class PythonAiClientTest {

    private MockWebServer server;
    private PythonAiClient client;

    @BeforeEach
    void setUp() throws IOException {
        server = new MockWebServer();
        server.start();

        ObjectMapper snakeMapper = new ObjectMapper()
                .setPropertyNamingStrategy(PropertyNamingStrategies.SNAKE_CASE);

        RestClient restClient = RestClient.builder()
                .baseUrl(server.url("/").toString())
                .messageConverters(converters -> {
                    converters.removeIf(MappingJackson2HttpMessageConverter.class::isInstance);
                    converters.add(new MappingJackson2HttpMessageConverter(snakeMapper));
                })
                .build();

        ExchangeStrategies strategies = ExchangeStrategies.builder()
                .codecs(cfg -> {
                    cfg.defaultCodecs().jackson2JsonEncoder(new Jackson2JsonEncoder(snakeMapper));
                    cfg.defaultCodecs().jackson2JsonDecoder(new Jackson2JsonDecoder(snakeMapper));
                })
                .build();
        WebClient webClient = WebClient.builder()
                .baseUrl(server.url("/").toString())
                .exchangeStrategies(strategies)
                .build();

        RagProperties props = new RagProperties();
        props.getAi().setInternalToken("secret-token-xyz");
        client = new PythonAiClient(restClient, webClient, props);
    }

    @AfterEach
    void tearDown() throws IOException {
        MDC.clear();
        server.shutdown();
    }

    @Test
    void sendsInternalHeadersAndParsesSyncIngestAndAsk() throws InterruptedException {
        server.enqueue(new MockResponse()
                .setHeader("Content-Type", "application/json")
                .setBody("""
                        {"document_id": 12, "mode": "sync", "status": "ready", "chunk_count": 4}
                        """));
        server.enqueue(new MockResponse()
                .setHeader("Content-Type", "application/json")
                .setBody("""
                        {"answer": "年假 5 天 [1]", "sources": [{"chunk_id": 1, "filename": "leave.md"}], "refused": false, "rewrite_applied": false}
                        """));

        MDC.put(RequestIdFilter.MDC_KEY, "req-abc-1");
        IngestResponse ingest = client.triggerIngest(12L, 7L, true);
        assertThat(ingest.documentId()).isEqualTo(12L);
        assertThat(ingest.status()).isEqualTo("ready");
        assertThat(ingest.chunkCount()).isEqualTo(4);

        RecordedRequest req1 = server.takeRequest();
        assertThat(req1.getPath()).isEqualTo("/internal/v1/ingest/documents/12");
        assertThat(req1.getHeader("X-Internal-Token")).isEqualTo("secret-token-xyz");
        assertThat(req1.getHeader("X-Request-Id")).isEqualTo("req-abc-1");
        assertThat(req1.getBody().readUtf8()).contains("\"user_id\":7");

        RagAskResponse askResp = client.ask(new RagAskRequest(3L, 7L, "年假几天", "年假几天", List.of(), null));
        assertThat(askResp.answer()).contains("年假 5 天");
        assertThat(askResp.sources()).hasSize(1);
        assertThat(askResp.refused()).isFalse();

        RecordedRequest req2 = server.takeRequest();
        assertThat(req2.getBody().readUtf8()).contains("\"user_id\":7");
    }

    @Test
    void parsesStreamingSseFramesInOrder() {
        String sseBody = """
                data: {"type":"sources","sources":[{"chunk_id":10,"filename":"faq.md","snippet":"示例","score":0.9}]}

                data: {"type":"delta","text":"弹性打卡"}

                data: {"type":"delta","text":"九点到十点 [1]"}

                data: {"type":"done","refused":false}

                """;
        server.enqueue(new MockResponse()
                .setHeader("Content-Type", "text/event-stream; charset=utf-8")
                .setBody(sseBody));

        List<ServerSentEvent<String>> events = client
                .askStream(new RagAskRequest(1L, 7L, "几点上班", "几点上班", List.of(), null))
                .collectList()
                .block();

        assertThat(events).hasSize(4);
        assertThat(events.get(0).data()).contains("\"type\":\"sources\"");
        assertThat(events.get(1).data()).contains("弹性打卡");
        assertThat(events.get(2).data()).contains("九点到十点");
        assertThat(events.get(3).data()).contains("\"type\":\"done\"");
    }

    @Test
    void forwardMcpPreservesSuccessAnd401WwwAuthenticateHeaders() throws InterruptedException {
        server.enqueue(new MockResponse()
                .setResponseCode(200)
                .setHeader("Content-Type", "application/json")
                .setHeader("MCP-Protocol-Version", "2025-03-26")
                .setBody("{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"tools\":[]}}"));
        server.enqueue(new MockResponse()
                .setResponseCode(401)
                .setHeader("Content-Type", "application/json")
                .setHeader("WWW-Authenticate", "Bearer error=\"invalid_token\"")
                .setHeader("MCP-Protocol-Version", "2025-03-26")
                .setBody("{\"detail\":\"无效或过期的令牌\"}"));

        MDC.put(RequestIdFilter.MDC_KEY, "mcp-req-9");
        byte[] payload = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/list\"}".getBytes(StandardCharsets.UTF_8);

        ResponseEntity<byte[]> okResp = client.forwardMcp(payload, "Bearer jwt-123", "application/json");
        assertThat(okResp.getStatusCode()).isEqualTo(HttpStatus.OK);
        assertThat(new String(okResp.getBody(), StandardCharsets.UTF_8)).contains("\"tools\":[]");

        RecordedRequest mcpReq = server.takeRequest();
        assertThat(mcpReq.getPath()).isEqualTo("/mcp");
        assertThat(mcpReq.getHeader(HttpHeaders.AUTHORIZATION)).isEqualTo("Bearer jwt-123");
        assertThat(mcpReq.getHeader(RequestIdFilter.HEADER_NAME)).isEqualTo("mcp-req-9");

        ResponseEntity<byte[]> unauthResp = client.forwardMcp(payload, "Bearer expired", "application/json");
        assertThat(unauthResp.getStatusCode()).isEqualTo(HttpStatus.UNAUTHORIZED);
        assertThat(unauthResp.getHeaders().getFirst(HttpHeaders.WWW_AUTHENTICATE))
                .isEqualTo("Bearer error=\"invalid_token\"");
        assertThat(unauthResp.getHeaders().getFirst("MCP-Protocol-Version")).isEqualTo("2025-03-26");
        assertThat(new String(unauthResp.getBody(), StandardCharsets.UTF_8)).contains("无效或过期的令牌");
    }

    @Test
    void forwardMcpThrowsBadGatewayWhenUpstreamUnreachable() throws IOException {
        server.shutdown();
        assertThatThrownBy(() -> client.forwardMcp("{}".getBytes(StandardCharsets.UTF_8), null, "application/json"))
                .isInstanceOf(ApiException.class)
                .extracting("status")
                .isEqualTo(HttpStatus.BAD_GATEWAY);
    }

    @Test
    void httpClientConfigForcesHttp11WithoutH2cUpgradeHeaders() throws InterruptedException {
        server.enqueue(new MockResponse()
                .setResponseCode(200)
                .setHeader("Content-Type", "application/json")
                .setBody("{\"ok\":true}"));

        RagProperties props = new RagProperties();
        props.getAi().setBaseUrl(server.url("/").toString());
        RestClient configured = new HttpClientConfig().pythonRestClient(RestClient.builder(), props);

        String body = configured.post()
                .uri("/internal/v1/rag/ask")
                .header("Content-Type", "application/json")
                .body("{\"kb_id\":1,\"user_id\":1,\"question\":\"hi\"}")
                .retrieve()
                .body(String.class);

        assertThat(body).isEqualTo("{\"ok\":true}");
        RecordedRequest recorded = server.takeRequest();
        assertThat(recorded.getRequestLine()).endsWith("HTTP/1.1");
        assertThat(recorded.getHeader("Upgrade")).isNull();
        assertThat(recorded.getHeader("HTTP2-Settings")).isNull();
    }
}
