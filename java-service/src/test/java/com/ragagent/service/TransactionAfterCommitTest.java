package com.ragagent.service;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.reset;
import static org.mockito.Mockito.verify;

import com.ragagent.entity.DocumentEntity;
import com.ragagent.entity.KnowledgeBaseEntity;
import com.ragagent.entity.UserEntity;
import com.ragagent.mapper.DocumentMapper;
import com.ragagent.mapper.KnowledgeBaseMapper;
import com.ragagent.mapper.UserMapper;
import com.ragagent.storage.StorageService;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.test.context.ActiveProfiles;
import org.springframework.test.context.bean.override.mockito.MockitoBean;
import org.springframework.transaction.support.TransactionTemplate;

@SpringBootTest
@ActiveProfiles("test")
class TransactionAfterCommitTest {

    @Autowired
    private DocumentService documentService;

    @Autowired
    private KnowledgeBaseService knowledgeBaseService;

    @Autowired
    private TransactionTemplate transactionTemplate;

    @Autowired
    private UserMapper userMapper;

    @Autowired
    private KnowledgeBaseMapper knowledgeBaseMapper;

    @Autowired
    private DocumentMapper documentMapper;

    @MockitoBean
    private StorageService storageService;

    @MockitoBean
    private QaCacheService qaCacheService;

    @MockitoBean
    private StringRedisTemplate redisTemplate;

    private UserEntity owner;

    @BeforeEach
    void setUp() {
        reset(storageService, qaCacheService);
        owner = new UserEntity();
        owner.setEmail("tx-owner-" + System.nanoTime() + "@example.com");
        owner.setHashedPassword("hash");
        owner.setName("TxOwner");
        owner.setIsActive(true);
        userMapper.insert(owner);
    }

    private KnowledgeBaseEntity createKb(String name) {
        KnowledgeBaseEntity kb = new KnowledgeBaseEntity();
        kb.setName(name);
        kb.setDescription("desc");
        kb.setOwnerId(owner.getId());
        knowledgeBaseMapper.insert(kb);
        return kb;
    }

    private DocumentEntity createDoc(Long kbId, String storageKey) {
        DocumentEntity doc = new DocumentEntity();
        doc.setKnowledgeBaseId(kbId);
        doc.setFilename("doc.md");
        doc.setStorageKey(storageKey);
        doc.setFileType("md");
        doc.setFileSize(12);
        doc.setStatus(DocumentEntity.STATUS_READY);
        doc.setChunkCount(1);
        documentMapper.insert(doc);
        return doc;
    }

    @Test
    void deleteDocumentRunsStorageAndCacheCleanupOnlyAfterCommit() {
        KnowledgeBaseEntity kb = createKb("tx-doc-kb");
        DocumentEntity doc = createDoc(kb.getId(), "kb/" + kb.getId() + "/u1/doc.md");

        // 1. 事务回滚时：不得删除存储文件，也不得清缓存
        transactionTemplate.executeWithoutResult(status -> {
            documentService.deleteDocument(doc.getId(), owner.getId());
            verify(storageService, never()).delete(any());
            verify(qaCacheService, never()).invalidateKbCache(any());
            status.setRollbackOnly();
        });

        verify(storageService, never()).delete(any());
        verify(qaCacheService, never()).invalidateKbCache(any());
        assertThat(documentMapper.selectById(doc.getId())).isNotNull();

        // 2. 事务提交成功后：执行删文件与清缓存
        documentService.deleteDocument(doc.getId(), owner.getId());

        verify(storageService).delete(doc.getStorageKey());
        verify(qaCacheService).invalidateKbCache(kb.getId());
        assertThat(documentMapper.selectById(doc.getId())).isNull();
    }

    @Test
    void deleteKnowledgeBaseRunsStorageAndCacheCleanupOnlyAfterCommit() {
        KnowledgeBaseEntity kb = createKb("tx-kb-delete");
        DocumentEntity d1 = createDoc(kb.getId(), "kb/" + kb.getId() + "/u1/a.md");
        DocumentEntity d2 = createDoc(kb.getId(), "kb/" + kb.getId() + "/u2/b.md");

        // 1. 事务回滚时：不得删除任何文件，也不得清缓存
        transactionTemplate.executeWithoutResult(status -> {
            knowledgeBaseService.delete(kb.getId(), owner.getId());
            verify(storageService, never()).delete(any());
            verify(qaCacheService, never()).invalidateKbCache(any());
            status.setRollbackOnly();
        });

        verify(storageService, never()).delete(any());
        verify(qaCacheService, never()).invalidateKbCache(any());
        assertThat(knowledgeBaseMapper.selectById(kb.getId())).isNotNull();

        // 2. 事务提交成功后：删除全部存储文件并清理该库缓存
        knowledgeBaseService.delete(kb.getId(), owner.getId());

        verify(storageService).delete(d1.getStorageKey());
        verify(storageService).delete(d2.getStorageKey());
        verify(qaCacheService).invalidateKbCache(kb.getId());
        assertThat(knowledgeBaseMapper.selectById(kb.getId())).isNull();
    }
}
