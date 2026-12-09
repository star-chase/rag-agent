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
        java.net.http.HttpClient jdkClient = java.net.http.HttpClient.newBuilder()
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
