package com.ragagent.service;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.anyList;
import static org.mockito.ArgumentMatchers.anyLong;
import static org.mockito.ArgumentMatchers.anyString;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.reset;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import com.ragagent.client.PythonAiClient;
import com.ragagent.common.ApiException;
import com.ragagent.dto.InternalAiDtos.HistoryTurn;
import com.ragagent.dto.InternalAiDtos.RagAskRequest;
import com.ragagent.dto.InternalAiDtos.RagAskResponse;
import com.ragagent.dto.KnowledgeBaseDtos.KnowledgeBaseOut;
import com.ragagent.dto.KnowledgeBaseDtos.KnowledgeBaseUpdateRequest;
import com.ragagent.entity.ConversationEntity;
import com.ragagent.entity.DocumentEntity;
import com.ragagent.entity.KnowledgeBaseEntity;
import com.ragagent.entity.MessageEntity;
import com.ragagent.entity.UserEntity;
import com.ragagent.mapper.ChunkMapper;
import com.ragagent.mapper.ConversationMapper;
import com.ragagent.mapper.DocumentMapper;
import com.ragagent.mapper.KnowledgeBaseMapper;
import com.ragagent.mapper.MessageMapper;
import com.ragagent.mapper.UserMapper;
import com.ragagent.service.QaCacheService.CacheLookupResult;
import com.ragagent.storage.StorageService;
import java.nio.charset.StandardCharsets;
import java.time.OffsetDateTime;
import java.time.ZoneOffset;
import java.util.List;
import java.util.Optional;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.mockito.ArgumentCaptor;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.mock.web.MockMultipartFile;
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

    @Autowired
    private ConversationMapper conversationMapper;

    @Autowired
    private MessageMapper messageMapper;

    @Autowired
    private ChatService chatService;

    @MockitoBean
    private StorageService storageService;

    @MockitoBean
    private QaCacheService qaCacheService;

    @MockitoBean
    private PythonAiClient pythonAiClient;

    @MockitoBean
    private StringRedisTemplate redisTemplate;

    private UserEntity owner;

    @BeforeEach
    void setUp() {
        reset(storageService, qaCacheService, pythonAiClient);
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

    @Test
    void uploadCleansUpOrphanStorageObjectWhenDbInsertFails() {
        KnowledgeBaseEntity kb = createKb("s2-orphan-kb");
        DocumentMapper failingDocMapper = mock(DocumentMapper.class);
        when(failingDocMapper.insert(any(DocumentEntity.class))).thenThrow(new RuntimeException("simulated db error"));

        DocumentService isolatedService = new DocumentService(
                knowledgeBaseService,
                failingDocMapper,
                mock(ChunkMapper.class),
                storageService,
                pythonAiClient,
                qaCacheService,
                transactionTemplate
        );

        MockMultipartFile file = new MockMultipartFile(
                "file", "orphan.md", "text/markdown", "# content".getBytes(StandardCharsets.UTF_8)
        );
        assertThatThrownBy(() -> isolatedService.upload(kb.getId(), owner.getId(), file))
                .isInstanceOf(RuntimeException.class)
                .hasMessageContaining("simulated db error");

        ArgumentCaptor<String> uploadedKey = ArgumentCaptor.forClass(String.class);
        verify(storageService).upload(uploadedKey.capture(), any(), any());
        verify(storageService).delete(uploadedKey.getValue());
    }

    @Test
    void updateKnowledgeBaseRefreshesUpdatedAtAndRejectsBlankName() {
        KnowledgeBaseEntity kb = createKb("s7-before");
        OffsetDateTime staleTime = OffsetDateTime.now(ZoneOffset.UTC).minusHours(2);
        kb.setUpdatedAt(staleTime);
        knowledgeBaseMapper.updateById(kb);
        // 显式写入过期时间后再通过 service.update 验证 updateFill 强制刷新 updated_at
        KnowledgeBaseEntity reloaded = knowledgeBaseMapper.selectById(kb.getId());
        OffsetDateTime beforeUpdate = reloaded.getUpdatedAt();

        // 空白名称必须被拒绝
        assertThatThrownBy(() -> knowledgeBaseService.update(kb.getId(), owner.getId(),
                new KnowledgeBaseUpdateRequest("   ", null)))
                .isInstanceOf(ApiException.class);

        try {
            Thread.sleep(15);
        } catch (InterruptedException ignored) {
            Thread.currentThread().interrupt();
        }
        KnowledgeBaseOut updated = knowledgeBaseService.update(
                kb.getId(), owner.getId(), new KnowledgeBaseUpdateRequest("s7-after", "updated")
        );
        assertThat(updated.name()).isEqualTo("s7-after");
        assertThat(updated.updatedAt()).isAfter(beforeUpdate);
    }

    @Test
    void askLoadsOnlyLatestTenHistoryTurnsInChronologicalOrder() {
        KnowledgeBaseEntity kb = createKb("s8-history-kb");
        ConversationEntity conv = new ConversationEntity();
        conv.setUserId(owner.getId());
        conv.setKnowledgeBaseId(kb.getId());
        conv.setTitle("long-conv");
        conversationMapper.insert(conv);

        for (int i = 1; i <= 15; i++) {
            MessageEntity msg = new MessageEntity();
            msg.setConversationId(conv.getId());
            msg.setRole(i % 2 == 1 ? "user" : "assistant");
            msg.setContent("turn-" + i);
            messageMapper.insert(msg);
        }

        when(qaCacheService.lookupOrResolve(anyLong(), anyString(), anyList()))
                .thenReturn(new CacheLookupResult(Optional.empty(), "最新问题", List.of("qa:" + kb.getId() + ":k")));
        when(pythonAiClient.ask(any(RagAskRequest.class)))
                .thenReturn(new RagAskResponse("回答", List.of(), false, false, null));

        chatService.ask(owner, conv.getId(), "最新问题");

        ArgumentCaptor<RagAskRequest> reqCaptor = ArgumentCaptor.forClass(RagAskRequest.class);
        verify(pythonAiClient).ask(reqCaptor.capture());
        List<HistoryTurn> sentHistory = reqCaptor.getValue().history();
        assertThat(sentHistory).hasSize(10);
        assertThat(sentHistory.get(0).content()).isEqualTo("turn-6");
        assertThat(sentHistory.get(9).content()).isEqualTo("turn-15");
        assertThat(reqCaptor.getValue().userId()).isEqualTo(owner.getId());
    }
}
