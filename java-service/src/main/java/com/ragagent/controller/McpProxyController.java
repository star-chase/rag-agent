package com.ragagent.controller;

import com.ragagent.client.PythonAiClient;
import io.swagger.v3.oas.annotations.Operation;
import io.swagger.v3.oas.annotations.tags.Tag;
import org.springframework.http.HttpHeaders;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RestController;

/**
 * MCP Streamable HTTP 透明代理：
 * 将外部发往 Java 8080 端口的 POST /mcp 请求（含 Bearer JWT）转发至 Python MCP 协议层，
 * 复用 Java 与 Python 共享的 HS256 JWT 身份体系。
 */
@RestController
@Tag(name = "mcp", description = "MCP Streamable HTTP 代理端点")
public class McpProxyController {

    private final PythonAiClient pythonAiClient;

    public McpProxyController(PythonAiClient pythonAiClient) {
        this.pythonAiClient = pythonAiClient;
    }

    @PostMapping("/mcp")
    @Operation(summary = "转发 MCP JSON-RPC 2.0 请求到 Python AI 服务")
    public ResponseEntity<byte[]> proxyMcp(
            @RequestBody(required = false) byte[] rawBody,
            @RequestHeader(value = HttpHeaders.AUTHORIZATION, required = false) String authorization,
            @RequestHeader(value = HttpHeaders.CONTENT_TYPE, required = false) String contentType
    ) {
        return pythonAiClient.forwardMcp(rawBody, authorization, contentType);
    }
}
