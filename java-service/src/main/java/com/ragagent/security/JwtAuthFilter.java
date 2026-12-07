package com.ragagent.security;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.ragagent.common.ApiException;
import com.ragagent.config.RagProperties;
import com.ragagent.entity.UserEntity;
import com.ragagent.mapper.UserMapper;
import jakarta.servlet.FilterChain;
import jakarta.servlet.ServletException;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.Map;
import org.springframework.core.Ordered;
import org.springframework.core.annotation.Order;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpMethod;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Component;
import org.springframework.web.filter.OncePerRequestFilter;

@Component
@Order(Ordered.HIGHEST_PRECEDENCE + 10)
public class JwtAuthFilter extends OncePerRequestFilter {

    public static final String USER_ATTR = "RAG_CURRENT_USER";

    private final JwtService jwtService;
    private final UserMapper userMapper;
    private final ObjectMapper objectMapper;
    private final String apiPrefix;

    public JwtAuthFilter(
            JwtService jwtService,
            UserMapper userMapper,
            ObjectMapper objectMapper,
            RagProperties properties
    ) {
        this.jwtService = jwtService;
        this.userMapper = userMapper;
        this.objectMapper = objectMapper;
        this.apiPrefix = properties.getApiV1Prefix();
    }

    @Override
    protected boolean shouldNotFilter(HttpServletRequest request) {
        if (HttpMethod.OPTIONS.matches(request.getMethod())) {
            return true;
        }
        String path = request.getRequestURI();
        if (!path.startsWith(apiPrefix + "/")) {
            return true;
        }
        return path.equals(apiPrefix + "/health")
                || path.startsWith(apiPrefix + "/auth/");
    }

    @Override
    protected void doFilterInternal(
            HttpServletRequest request,
            HttpServletResponse response,
            FilterChain filterChain
    ) throws ServletException, IOException {
        String authHeader = request.getHeader(HttpHeaders.AUTHORIZATION);
        if (authHeader == null || !authHeader.regionMatches(true, 0, "Bearer ", 0, 7)) {
            writeUnauthorized(response, "未提供有效的身份凭证");
            return;
        }
        String token = authHeader.substring(7).trim();
        if (token.isEmpty()) {
            writeUnauthorized(response, "未提供有效的身份凭证");
            return;
        }
        try {
            Long userId = jwtService.parseUserId(token);
            UserEntity user = userMapper.selectById(userId);
            if (user == null || !Boolean.TRUE.equals(user.getIsActive())) {
                writeUnauthorized(response, "无效或过期的凭证");
                return;
            }
            request.setAttribute(USER_ATTR, user);
            filterChain.doFilter(request, response);
        } catch (ApiException ex) {
            writeUnauthorized(response, ex.getDetail());
        }
    }

    private void writeUnauthorized(HttpServletResponse response, String detail) throws IOException {
        response.setStatus(HttpStatus.UNAUTHORIZED.value());
        response.setHeader(HttpHeaders.WWW_AUTHENTICATE, "Bearer");
        response.setCharacterEncoding(StandardCharsets.UTF_8.name());
        response.setContentType(MediaType.APPLICATION_JSON_VALUE);
        response.getWriter().write(objectMapper.writeValueAsString(Map.of("detail", detail)));
    }
}
