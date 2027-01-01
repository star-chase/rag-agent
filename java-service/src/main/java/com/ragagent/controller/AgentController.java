package com.ragagent.controller;

import com.ragagent.agent.AgentActionService;
import com.ragagent.agent.AgentService;
import com.ragagent.dto.AgentDtos.ActionResultOut;
import com.ragagent.dto.AgentDtos.AgentChatRequest;
import com.ragagent.dto.AgentDtos.AgentChatResponse;
import com.ragagent.dto.AgentDtos.AgentRunOut;
import com.ragagent.entity.UserEntity;
import com.ragagent.security.CurrentUser;
import io.swagger.v3.oas.annotations.Operation;
import io.swagger.v3.oas.annotations.tags.Tag;
import jakarta.servlet.http.HttpServletResponse;
import jakarta.validation.Valid;
import org.springframework.http.MediaType;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.servlet.mvc.method.annotation.SseEmitter;

@RestController
@RequestMapping("${rag.api-v1-prefix:/api/v1}/agent")
@Tag(name = "agent", description = "Java 原生 Agent：工具调用循环在业务侧运行；写操作需用户确认")
public class AgentController {

    private final AgentService agentService;
    private final AgentActionService actionService;

    public AgentController(AgentService agentService, AgentActionService actionService) {
        this.agentService = agentService;
        this.actionService = actionService;
    }

    @PostMapping("/chat")
    @Operation(summary = "Agent 对话（非流式）")
    public AgentChatResponse chat(
            @Valid @RequestBody AgentChatRequest request,
            @CurrentUser UserEntity user,
            HttpServletResponse response
    ) {
        return agentService.chat(user, request, response);
    }

    @PostMapping(value = "/chat-stream", produces = MediaType.TEXT_EVENT_STREAM_VALUE)
    @Operation(summary = "Agent 对话（SSE：run_started/step/tool_call/tool_result/confirmation_required/delta/done）")
    public SseEmitter chatStream(
            @Valid @RequestBody AgentChatRequest request,
            @CurrentUser UserEntity user,
            HttpServletResponse response
    ) {
        response.setHeader("Cache-Control", "no-cache");
        response.setHeader("X-Accel-Buffering", "no");
        return agentService.chatStream(user, request, response);
    }

    @PostMapping("/actions/{actionToken}/confirm")
    @Operation(summary = "确认执行 Agent 提议的写操作（幂等）")
    public ActionResultOut confirm(@PathVariable String actionToken, @CurrentUser UserEntity user) {
        return actionService.confirm(user.getId(), actionToken);
    }

    @PostMapping("/actions/{actionToken}/cancel")
    @Operation(summary = "取消 Agent 提议的写操作")
    public ActionResultOut cancel(@PathVariable String actionToken, @CurrentUser UserEntity user) {
        return actionService.cancel(user.getId(), actionToken);
    }

    @GetMapping("/runs/{runId}")
    @Operation(summary = "查看一次 Agent 运行的可观测记录（步数/工具调用/耗时/token）")
    public AgentRunOut getRun(@PathVariable Long runId, @CurrentUser UserEntity user) {
        return agentService.getRun(user.getId(), runId);
    }
}
