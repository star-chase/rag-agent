package com.ragagent.controller;

import com.ragagent.dto.DocumentDtos.ChunkOut;
import com.ragagent.dto.DocumentDtos.DocumentOut;
import com.ragagent.dto.DocumentDtos.DocumentStatusOut;
import com.ragagent.entity.DocumentEntity;
import com.ragagent.entity.UserEntity;
import com.ragagent.security.CurrentUser;
import com.ragagent.service.DocumentService;
import io.swagger.v3.oas.annotations.Operation;
import io.swagger.v3.oas.annotations.tags.Tag;
import java.util.List;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.DeleteMapping;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.ResponseStatus;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.multipart.MultipartFile;

@RestController
@RequestMapping("${rag.api-v1-prefix:/api/v1}")
@Tag(name = "documents", description = "文档管理路由：上传 / 列表 / 状态 / 分块查看 / 删除")
public class DocumentController {

    private final DocumentService documentService;

    public DocumentController(DocumentService documentService) {
        this.documentService = documentService;
    }

    @PostMapping(
            value = "/knowledge-bases/{kbId}/documents",
            consumes = MediaType.MULTIPART_FORM_DATA_VALUE
    )
    @Operation(summary = "上传文档并触发 Python AI 异步摄入（已落库但触发摄入失败时返回 202 + failed 状态，可调用 retry 重试）")
    public ResponseEntity<DocumentOut> upload(
            @PathVariable Long kbId,
            @RequestParam("file") MultipartFile file,
            @CurrentUser UserEntity user
    ) {
        DocumentOut out = documentService.upload(kbId, user.getId(), file);
        HttpStatus status = DocumentEntity.STATUS_FAILED.equals(out.status())
                ? HttpStatus.ACCEPTED
                : HttpStatus.CREATED;
        return ResponseEntity.status(status).body(out);
    }

    @PostMapping("/documents/{docId}/retry")
    @Operation(summary = "重试失败文档的 AI 摄入流水线")
    public ResponseEntity<DocumentOut> retry(@PathVariable Long docId, @CurrentUser UserEntity user) {
        DocumentOut out = documentService.retryIngest(docId, user.getId());
        HttpStatus status = DocumentEntity.STATUS_READY.equals(out.status())
                ? HttpStatus.OK
                : HttpStatus.ACCEPTED;
        return ResponseEntity.status(status).body(out);
    }

    @GetMapping("/knowledge-bases/{kbId}/documents")
    @Operation(summary = "知识库内文档列表")
    public List<DocumentOut> list(@PathVariable Long kbId, @CurrentUser UserEntity user) {
        return documentService.listDocuments(kbId, user.getId());
    }

    @GetMapping("/documents/{docId}")
    @Operation(summary = "文档详情")
    public DocumentOut get(@PathVariable Long docId, @CurrentUser UserEntity user) {
        return documentService.getDocument(docId, user.getId());
    }

    @GetMapping("/documents/{docId}/chunks")
    @Operation(summary = "查看文档分块内容（不含向量）")
    public List<ChunkOut> chunks(@PathVariable Long docId, @CurrentUser UserEntity user) {
        return documentService.listDocumentChunks(docId, user.getId());
    }

    @GetMapping("/documents/{docId}/status")
    @Operation(summary = "查询文档摄入状态")
    public DocumentStatusOut status(@PathVariable Long docId, @CurrentUser UserEntity user) {
        return documentService.getDocumentStatus(docId, user.getId());
    }

    @DeleteMapping("/documents/{docId}")
    @ResponseStatus(HttpStatus.NO_CONTENT)
    @Operation(summary = "删除文档及对象存储文件")
    public void delete(@PathVariable Long docId, @CurrentUser UserEntity user) {
        documentService.deleteDocument(docId, user.getId());
    }
}
