package com.ragagent.controller;

import com.ragagent.dto.ChatDtos.AskRequest;
import com.ragagent.dto.ChatDtos.AskResponse;
import com.ragagent.dto.ChatDtos.ConversationCreateRequest;
import com.ragagent.dto.ChatDtos.ConversationOut;
import com.ragagent.dto.ChatDtos.MessageOut;
import com.ragagent.entity.UserEntity;
import com.ragagent.security.CurrentUser;
import com.ragagent.service.ChatService;
import io.swagger.v3.oas.annotations.Operation;
import io.swagger.v3.oas.annotations.tags.Tag;
import jakarta.servlet.http.HttpServletResponse;
import jakarta.validation.Valid;
import java.util.List;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.web.bind.annotation.DeleteMapping;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.ResponseStatus;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.servlet.mvc.method.annotation.SseEmitter;

@RestController
@RequestMapping("${rag.api-v1-prefix:/api/v1}/conversations")
@Tag(name = "conversations", description = "对话与 RAG 问答路由（非流式 & 两段短事务 SSE 流式）")
public class ConversationController {

    private final ChatService chatService;

    public ConversationController(ChatService chatService) {
        this.chatService = chatService;
    }

    @PostMapping
    @ResponseStatus(HttpStatus.CREATED)
    @Operation(summary = "创建会话")
    public ConversationOut create(
            @Valid @RequestBody ConversationCreateRequest request,
            @CurrentUser UserEntity user
    ) {
        return chatService.createConversation(user, request);
    }

    @GetMapping
    @Operation(summary = "会话列表")
    public List<ConversationOut> list(@CurrentUser UserEntity user) {
        return chatService.listConversations(user.getId());
    }

    @GetMapping("/{convId}/messages")
    @Operation(summary = "会话消息历史")
    public List<MessageOut> listMessages(@PathVariable Long convId, @CurrentUser UserEntity user) {
        return chatService.listMessages(convId, user.getId());
    }

    @PostMapping("/{convId}/ask")
    @Operation(summary = "非流式 RAG 问答")
    public AskResponse ask(
            @PathVariable Long convId,
            @Valid @RequestBody AskRequest request,
            @CurrentUser UserEntity user,
            HttpServletResponse response
    ) {
        return chatService.ask(user, convId, request.question(), response);
    }

    @PostMapping(value = "/{convId}/ask-stream", produces = MediaType.TEXT_EVENT_STREAM_VALUE)
    @Operation(summary = "两段短事务 SSE 流式问答")
    public SseEmitter askStream(
            @PathVariable Long convId,
            @Valid @RequestBody AskRequest request,
            @CurrentUser UserEntity user,
            HttpServletResponse response
    ) {
        response.setHeader("Cache-Control", "no-cache");
        response.setHeader("X-Accel-Buffering", "no");
        return chatService.askStream(user, convId, request.question(), response);
    }

    @DeleteMapping("/{convId}")
    @ResponseStatus(HttpStatus.NO_CONTENT)
    @Operation(summary = "删除会话")
    public void delete(@PathVariable Long convId, @CurrentUser UserEntity user) {
        chatService.deleteConversation(convId, user.getId());
    }
}
