package com.ragagent.controller;

import com.ragagent.dto.KnowledgeBaseDtos.KnowledgeBaseCreateRequest;
import com.ragagent.dto.KnowledgeBaseDtos.KnowledgeBaseOut;
import com.ragagent.dto.KnowledgeBaseDtos.KnowledgeBaseUpdateRequest;
import com.ragagent.dto.KnowledgeBaseDtos.KnowledgeBaseWithStats;
import com.ragagent.entity.UserEntity;
import com.ragagent.security.CurrentUser;
import com.ragagent.service.KnowledgeBaseService;
import io.swagger.v3.oas.annotations.Operation;
import io.swagger.v3.oas.annotations.tags.Tag;
import jakarta.validation.Valid;
import java.util.List;
import org.springframework.http.HttpStatus;
import org.springframework.web.bind.annotation.DeleteMapping;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PatchMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.ResponseStatus;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("${rag.api-v1-prefix:/api/v1}/knowledge-bases")
@Tag(name = "knowledge-bases", description = "知识库 CRUD 路由（多租户隔离）")
public class KnowledgeBaseController {

    private final KnowledgeBaseService knowledgeBaseService;

    public KnowledgeBaseController(KnowledgeBaseService knowledgeBaseService) {
        this.knowledgeBaseService = knowledgeBaseService;
    }

    @GetMapping
    @Operation(summary = "知识库列表（附带文档总数与就绪数）")
    public List<KnowledgeBaseWithStats> list(@CurrentUser UserEntity user) {
        return knowledgeBaseService.listKnowledgeBases(user.getId());
    }

    @PostMapping
    @ResponseStatus(HttpStatus.CREATED)
    @Operation(summary = "创建知识库")
    public KnowledgeBaseOut create(
            @Valid @RequestBody KnowledgeBaseCreateRequest request,
            @CurrentUser UserEntity user
    ) {
        return knowledgeBaseService.create(user.getId(), request);
    }

    @GetMapping("/{kbId}")
    @Operation(summary = "知识库详情")
    public KnowledgeBaseOut get(@PathVariable Long kbId, @CurrentUser UserEntity user) {
        return KnowledgeBaseOut.from(knowledgeBaseService.requireOwned(kbId, user.getId()));
    }

    @PatchMapping("/{kbId}")
    @Operation(summary = "更新知识库")
    public KnowledgeBaseOut update(
            @PathVariable Long kbId,
            @Valid @RequestBody KnowledgeBaseUpdateRequest request,
            @CurrentUser UserEntity user
    ) {
        return knowledgeBaseService.update(kbId, user.getId(), request);
    }

    @DeleteMapping("/{kbId}")
    @ResponseStatus(HttpStatus.NO_CONTENT)
    @Operation(summary = "删除知识库")
    public void delete(@PathVariable Long kbId, @CurrentUser UserEntity user) {
        knowledgeBaseService.delete(kbId, user.getId());
    }
}
