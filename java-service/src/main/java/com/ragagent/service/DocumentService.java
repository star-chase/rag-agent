package com.ragagent.service;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.ragagent.client.PythonAiClient;
import com.ragagent.common.ApiException;
import com.ragagent.common.TransactionHooks;
import com.ragagent.dto.DocumentDtos.ChunkOut;
import com.ragagent.dto.DocumentDtos.DocumentOut;
import com.ragagent.dto.DocumentDtos.DocumentStatusOut;
import com.ragagent.dto.InternalAiDtos.IngestResponse;
import com.ragagent.entity.DocumentEntity;
import com.ragagent.entity.KnowledgeBaseEntity;
import com.ragagent.mapper.ChunkMapper;
import com.ragagent.mapper.DocumentMapper;
import com.ragagent.storage.StorageService;
import java.io.IOException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Consumer;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.transaction.support.TransactionTemplate;
import org.springframework.web.multipart.MultipartFile;

@Service
public class DocumentService {

    public static final int MAX_UPLOAD_SIZE = 10 * 1024 * 1024;
    private static final Logger log = LoggerFactory.getLogger(DocumentService.class);

    private final KnowledgeBaseService knowledgeBaseService;
    private final DocumentMapper documentMapper;
    private final ChunkMapper chunkMapper;
    private final StorageService storageService;
    private final PythonAiClient pythonAiClient;
    private final QaCacheService qaCacheService;
    private final TransactionTemplate transactionTemplate;

    public DocumentService(
            KnowledgeBaseService knowledgeBaseService,
            DocumentMapper documentMapper,
            ChunkMapper chunkMapper,
            StorageService storageService,
            PythonAiClient pythonAiClient,
            QaCacheService qaCacheService,
            TransactionTemplate transactionTemplate
    ) {
        this.knowledgeBaseService = knowledgeBaseService;
        this.documentMapper = documentMapper;
        this.chunkMapper = chunkMapper;
        this.storageService = storageService;
        this.pythonAiClient = pythonAiClient;
        this.qaCacheService = qaCacheService;
        this.transactionTemplate = transactionTemplate;
    }

    public DocumentOut upload(Long kbId, Long ownerId, MultipartFile file) {
        KnowledgeBaseEntity kb = knowledgeBaseService.requireOwned(kbId, ownerId);
        if (file == null) {
            throw ApiException.badRequest("未上传文件");
        }
        String filename = (file.getOriginalFilename() == null || file.getOriginalFilename().isBlank())
                ? "unnamed"
                : file.getOriginalFilename();
        String fileType = StorageService.guessFileType(filename);

        if (file.getSize() > MAX_UPLOAD_SIZE) {
            throw ApiException.payloadTooLarge("文件超过 10MB 限制");
        }

        byte[] data;
        try {
            data = file.getBytes();
        } catch (IOException ex) {
            throw ApiException.badRequest("读取上传文件失败");
        }
        if (data.length == 0) {
            throw ApiException.badRequest("文件内容为空");
        }
        if (data.length > MAX_UPLOAD_SIZE) {
            throw ApiException.payloadTooLarge("文件超过 10MB 限制");
        }

        String storageKey = StorageService.makeStorageKey(kb.getId(), filename);
        storageService.upload(storageKey, data, file.getContentType());

        // 短事务先落库并提交，确保下游 Python / Celery Worker 立即可见该文档记录；
        // 若 DB 落库或提交失败，立即清理已写入对象存储的文件，防止留下孤儿文件。
        DocumentEntity doc;
        try {
            doc = transactionTemplate.execute(status -> {
                DocumentEntity entity = new DocumentEntity();
                entity.setKnowledgeBaseId(kb.getId());
                entity.setFilename(filename);
                entity.setStorageKey(storageKey);
                entity.setFileType(fileType);
                entity.setFileSize(data.length);
                entity.setStatus(DocumentEntity.STATUS_PENDING);
                entity.setChunkCount(0);
                documentMapper.insert(entity);
                return entity;
            });
            if (doc == null || doc.getId() == null) {
                throw new IllegalStateException("创建文档记录失败");
            }
        } catch (RuntimeException ex) {
            deleteStorageQuietly(storageKey);
            throw ex;
        }

        return DocumentOut.from(dispatchIngestAndResolve(doc, ownerId));
    }

    public DocumentOut retryIngest(Long docId, Long ownerId) {
        DocumentEntity doc = requireOwnedDocument(docId, ownerId);
        if (!DocumentEntity.STATUS_FAILED.equals(doc.getStatus())) {
            throw ApiException.conflict("仅失败状态的文档支持重试摄入");
        }
        // 条件更新抢占：与 Agent 确认路径并发时，只有 UPDATE ... WHERE status='failed' 命中 1 行的一方触发摄入
        int won = documentMapper.markPendingIfFailed(doc.getId());
        if (won == 0) {
            throw ApiException.conflict("仅失败状态的文档支持重试摄入");
        }
        DocumentEntity reset = documentMapper.selectById(doc.getId());
        if (reset == null) {
            throw ApiException.notFound("文档不存在");
        }
        return DocumentOut.from(dispatchIngestAndResolve(reset, ownerId));
    }

    /** 触发摄入后的结果：dispatched=false 表示调用 Python 派发本身失败并已补偿回 failed。 */
    public record IngestDispatchResult(DocumentEntity document, boolean dispatched) {
    }

    /**
     * 触发 Python 摄入并回读最新状态；调用方必须已提交把文档置为 pending 的事务（Python 需要立即可见）。
     * 失败时补偿为 failed。也被 Agent 确认重试的流程复用。
     */
    public DocumentEntity dispatchIngestAndResolve(DocumentEntity doc, Long ownerId) {
        return dispatchIngestWithOutcome(doc, ownerId).document();
    }

    public IngestDispatchResult dispatchIngestWithOutcome(DocumentEntity doc, Long ownerId) {
        return dispatchIngestWithOutcome(doc, ownerId, null);
    }

    /**
     * 触发 Python 摄入并回读最新状态；派发失败时在同一补偿事务中把文档置回 failed 并执行可选回调
     * （供 AgentActionService 将文档补偿、action=failed 与审计日志原子落库在同一事务）。
     */
    public IngestDispatchResult dispatchIngestWithOutcome(
            DocumentEntity doc,
            Long ownerId,
            Consumer<DocumentEntity> onDispatchFailureInTx
    ) {
        try {
            IngestResponse ingestResp = pythonAiClient.triggerIngest(doc.getId(), ownerId, null);
            if (ingestResp != null && "sync".equalsIgnoreCase(ingestResp.mode())) {
                DocumentEntity refreshed = documentMapper.selectById(doc.getId());
                if (refreshed != null) {
                    return new IngestDispatchResult(refreshed, true);
                }
            }
            return new IngestDispatchResult(doc, true);
        } catch (RuntimeException ex) {
            log.error("Failed to dispatch ingest for doc_id={}: {}", doc.getId(), ex.getMessage());
            String rawErr = ex.getMessage() != null ? ex.getMessage() : "触发 AI 摄入失败";
            String boundedErr = rawErr.length() > 1000 ? rawErr.substring(0, 1000) : rawErr;
            DocumentEntity failedDoc = transactionTemplate.execute(status -> {
                DocumentEntity failed = documentMapper.selectById(doc.getId());
                if (failed != null && DocumentEntity.STATUS_PENDING.equals(failed.getStatus())) {
                    failed.setStatus(DocumentEntity.STATUS_FAILED);
                    failed.setErrorMessage(boundedErr);
                    documentMapper.updateById(failed);
                }
                if (onDispatchFailureInTx != null) {
                    DocumentEntity target = failed != null ? failed : doc;
                    if (target.getErrorMessage() == null) {
                        target.setErrorMessage(boundedErr);
                    }
                    onDispatchFailureInTx.accept(target);
                }
                return failed;
            });
            if (failedDoc != null) {
                return new IngestDispatchResult(failedDoc, false);
            }
            doc.setStatus(DocumentEntity.STATUS_FAILED);
            doc.setErrorMessage(boundedErr);
            return new IngestDispatchResult(doc, false);
        }
    }

    public List<DocumentOut> listDocuments(Long kbId, Long ownerId) {
        KnowledgeBaseEntity kb = knowledgeBaseService.requireOwned(kbId, ownerId);
        List<DocumentEntity> rows = documentMapper.selectList(
                new LambdaQueryWrapper<DocumentEntity>()
                        .eq(DocumentEntity::getKnowledgeBaseId, kb.getId())
                        .orderByDesc(DocumentEntity::getId)
        );
        return rows.stream().map(DocumentOut::from).toList();
    }

    /**
     * 批量列出多个知识库的文档（一次 SQL，避免逐库 N+1）；owner 过滤、可选状态过滤与每库条数上限均下推 SQL。
     * 非本人的知识库 ID 会被静默忽略。返回 kbId -> 文档列表（按 id 倒序）。
     */
    public Map<Long, List<DocumentOut>> listDocumentsByKbIds(List<Long> kbIds, Long ownerId) {
        return listDocumentsByKbIds(kbIds, ownerId, null, 0);
    }

    public Map<Long, List<DocumentOut>> listDocumentsByKbIds(
            List<Long> kbIds,
            Long ownerId,
            String status,
            int limitPerKb
    ) {
        if (kbIds == null || kbIds.isEmpty()) {
            return Map.of();
        }
        List<DocumentEntity> rows = documentMapper.findByKbIdsWithLimit(kbIds, ownerId, status, limitPerKb);
        Map<Long, List<DocumentOut>> grouped = new LinkedHashMap<>();
        for (DocumentEntity row : rows) {
            grouped.computeIfAbsent(row.getKnowledgeBaseId(), k -> new ArrayList<>()).add(DocumentOut.from(row));
        }
        return grouped;
    }

    /** 统计单个已校验归属知识库中的文档数（status 为空时统计全库真实总数）。 */
    public long countDocuments(Long kbId, String status) {
        LambdaQueryWrapper<DocumentEntity> query = new LambdaQueryWrapper<DocumentEntity>()
                .eq(DocumentEntity::getKnowledgeBaseId, kbId);
        if (status != null && !status.isBlank()) {
            query.eq(DocumentEntity::getStatus, status);
        }
        Long count = documentMapper.selectCount(query);
        return count == null ? 0L : count;
    }

    public DocumentEntity requireOwnedDocument(Long docId, Long ownerId) {
        DocumentEntity doc = documentMapper.findOwnedById(docId, ownerId);
        if (doc == null) {
            throw ApiException.notFound("文档不存在");
        }
        return doc;
    }

    public DocumentOut getDocument(Long docId, Long ownerId) {
        return DocumentOut.from(requireOwnedDocument(docId, ownerId));
    }

    public DocumentStatusOut getDocumentStatus(Long docId, Long ownerId) {
        return DocumentStatusOut.from(requireOwnedDocument(docId, ownerId));
    }

    public List<ChunkOut> listDocumentChunks(Long docId, Long ownerId) {
        DocumentEntity doc = requireOwnedDocument(docId, ownerId);
        return chunkMapper.findViewsByDocumentId(doc.getId()).stream()
                .map(ChunkOut::from)
                .toList();
    }

    @Transactional
    public void deleteDocument(Long docId, Long ownerId) {
        DocumentEntity doc = requireOwnedDocument(docId, ownerId);
        Long kbId = doc.getKnowledgeBaseId();
        String storageKey = doc.getStorageKey();
        documentMapper.deleteById(doc.getId());
        TransactionHooks.afterCommit(() -> {
            deleteStorageQuietly(storageKey);
            qaCacheService.invalidateKbCache(kbId);
        });
    }

    private void deleteStorageQuietly(String storageKey) {
        if (storageKey == null || storageKey.isBlank()) {
            return;
        }
        try {
            storageService.delete(storageKey);
        } catch (RuntimeException ex) {
            log.warn("Failed to delete storage object {} after commit: {}", storageKey, ex.getMessage());
        }
    }
}
