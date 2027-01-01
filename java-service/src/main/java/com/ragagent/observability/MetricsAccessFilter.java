package com.ragagent.observability;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.ragagent.client.PythonAiClient;
import com.ragagent.config.RagProperties;
import jakarta.servlet.FilterChain;
import jakarta.servlet.ServletException;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.Map;
import org.springframework.core.Ordered;
import org.springframework.core.annotation.Order;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Component;
import org.springframework.web.filter.OncePerRequestFilter;

/**
 * Actuator Prometheus 抓取端点安全边界：
 * - /actuator/health 保持轻量公开供探针使用；
 * - /actuator/prometheus 在非 dev/test 环境下默认要求携带 X-Internal-Token（常时比较），
 *   或通过 rag.observability.metrics-require-internal-token 显式控制。
 */
@Component
@Order(Ordered.HIGHEST_PRECEDENCE + 15)
public class MetricsAccessFilter extends OncePerRequestFilter {

    private final RagProperties properties;
    private final ObjectMapper objectMapper;

    public MetricsAccessFilter(RagProperties properties, ObjectMapper objectMapper) {
        this.properties = properties;
        this.objectMapper = objectMapper;
    }

    @Override
    protected boolean shouldNotFilter(HttpServletRequest request) {
        String path = request.getRequestURI();
        return path == null || !path.startsWith("/actuator/prometheus");
    }

    @Override
    protected void doFilterInternal(
            HttpServletRequest request,
            HttpServletResponse response,
            FilterChain filterChain
    ) throws ServletException, IOException {
        if (!properties.getObservability().isMetricsAuthRequired(properties.getEnv())) {
            filterChain.doFilter(request, response);
            return;
        }
        String expected = properties.getAi().getInternalToken();
        String provided = request.getHeader(PythonAiClient.INTERNAL_TOKEN_HEADER);
        if (expected == null || expected.isBlank() || provided == null || provided.isBlank()
                || !MessageDigest.isEqual(
                        expected.trim().getBytes(StandardCharsets.UTF_8),
                        provided.trim().getBytes(StandardCharsets.UTF_8))) {
            response.setStatus(HttpStatus.UNAUTHORIZED.value());
            response.setCharacterEncoding(StandardCharsets.UTF_8.name());
            response.setContentType(MediaType.APPLICATION_JSON_VALUE);
            response.getWriter().write(objectMapper.writeValueAsString(Map.of("detail", "未授权访问监控指标")));
            return;
        }
        filterChain.doFilter(request, response);
    }
}
