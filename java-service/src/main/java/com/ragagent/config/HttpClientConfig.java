package com.ragagent.config;

import io.netty.channel.ChannelOption;
import java.time.Duration;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.http.client.JdkClientHttpRequestFactory;
import org.springframework.http.client.reactive.ReactorClientHttpConnector;
import org.springframework.web.client.RestClient;
import org.springframework.web.reactive.function.client.WebClient;
import reactor.netty.http.client.HttpClient;

@Configuration
public class HttpClientConfig {

    @Bean("pythonRestClient")
    public RestClient pythonRestClient(RestClient.Builder builder, RagProperties properties) {
        // 显式锁定 HTTP/1.1：JDK HttpClient 默认优先 HTTP/2，对明文 http 会发 Upgrade: h2c，
        // 而 Python uvicorn/h11 不支持 h2c 升级，会直接返回 400 Bad Request。
        java.net.http.HttpClient jdkClient = java.net.http.HttpClient.newBuilder()
                .version(java.net.http.HttpClient.Version.HTTP_1_1)
                .connectTimeout(Duration.ofSeconds(properties.getAi().getConnectTimeoutSeconds()))
                .build();
        JdkClientHttpRequestFactory factory = new JdkClientHttpRequestFactory(jdkClient);
        factory.setReadTimeout(Duration.ofSeconds(properties.getAi().getReadTimeoutSeconds()));
        return builder
                .baseUrl(properties.getAi().getBaseUrl())
                .requestFactory(factory)
                .build();
    }

    @Bean("pythonWebClient")
    public WebClient pythonWebClient(WebClient.Builder builder, RagProperties properties) {
        HttpClient httpClient = HttpClient.create()
                .option(ChannelOption.CONNECT_TIMEOUT_MILLIS, properties.getAi().getConnectTimeoutSeconds() * 1000)
                .responseTimeout(Duration.ofSeconds(properties.getAi().getStreamTimeoutSeconds()));
        return builder
                .baseUrl(properties.getAi().getBaseUrl())
                .clientConnector(new ReactorClientHttpConnector(httpClient))
                .build();
    }
}
