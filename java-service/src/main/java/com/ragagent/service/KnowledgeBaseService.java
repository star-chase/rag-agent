package com.ragagent.service;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.ragagent.common.ApiException;
import com.ragagent.dto.KnowledgeBaseDtos.KnowledgeBaseCreateRequest;
import com.ragagent.dto.KnowledgeBaseDtos.KnowledgeBaseOut;
import com.ragagent.dto.KnowledgeBaseDtos.KnowledgeBaseUpdateRequest;
import com.ragagent.dto.KnowledgeBaseDtos.KnowledgeBaseWithStats;
import com.ragagent.entity.KnowledgeBaseEntity;
import com.ragagent.mapper.DocumentMapper;
import com.ragagent.mapper.KnowledgeBaseMapper;
import com.ragagent.storage.StorageService;
import java.util.ArrayList;
import java.util.List;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.transaction.support.TransactionSynchronization;
import org.springframework.transaction.support.TransactionSynchronizationManager;

@Service
public class KnowledgeBaseService {

    private static final Logger log = LoggerFactory.getLogger(KnowledgeBaseService.class);

    private final KnowledgeBaseMapper knowledgeBaseMapper;
    private final DocumentMapper documentMapper;
    private final StorageService storageService;
    private final QaCacheService qaCacheService;

    public KnowledgeBaseService(
            KnowledgeBaseMapper knowledgeBaseMapper,
            DocumentMapper documentMapper,
            StorageService storageService,
            QaCacheService qaCacheService
    ) {
        this.knowledgeBaseMapper = knowledgeBaseMapper;
        this.documentMapper = documentMapper;
        this.storageService = storageService;
        this.qaCacheService = qaCacheService;
    }

    public List<KnowledgeBaseWithStats> listKnowledgeBases(Long ownerId) {
        return knowledgeBaseMapper.listWithStats(ownerId);
    }

    public KnowledgeBaseEntity requireOwned(Long kbId, Long ownerId) {
        if (kbId == null) {
            throw ApiException.notFound("知识库不存在");
        }
        KnowledgeBaseEntity kb = knowledgeBaseMapper.selectOne(
                new LambdaQueryWrapper<KnowledgeBaseEntity>()
                        .eq(KnowledgeBaseEntity::getId, kbId)
                        .eq(KnowledgeBaseEntity::getOwnerId, ownerId)
        );
        if (kb == null) {
            throw ApiException.notFound("知识库不存在");
        }
        return kb;
    }

    @Transactional
    public KnowledgeBaseOut create(Long ownerId, KnowledgeBaseCreateRequest request) {
        KnowledgeBaseEntity kb = new KnowledgeBaseEntity();
        kb.setName(request.name().trim());
        kb.setDescription(request.description());
        kb.setOwnerId(ownerId);
        knowledgeBaseMapper.insert(kb);
        return KnowledgeBaseOut.from(kb);
    }

    @Transactional
    public KnowledgeBaseOut update(Long kbId, Long ownerId, KnowledgeBaseUpdateRequest request) {
        KnowledgeBaseEntity kb = requireOwned(kbId, ownerId);
        if (request.name() != null) {
            String trimmed = request.name().trim();
            if (trimmed.isEmpty()) {
                throw ApiException.badRequest("知识库名称不能为空");
            }
            kb.setName(trimmed);
        }
        if (request.description() != null) {
            kb.setDescription(request.description());
        }
        knowledgeBaseMapper.updateById(kb);
        return KnowledgeBaseOut.from(kb);
    }

    @Transactional
    public void delete(Long kbId, Long ownerId) {
        KnowledgeBaseEntity kb = requireOwned(kbId, ownerId);
        Long targetKbId = kb.getId();
        List<String> rawKeys = documentMapper.findStorageKeysByKbId(targetKbId);
        List<String> storageKeys = rawKeys == null ? List.of() : new ArrayList<>(rawKeys);
        knowledgeBaseMapper.deleteById(targetKbId);
        runAfterCommit(() -> {
            for (String key : storageKeys) {
                deleteStorageQuietly(key);
            }
            qaCacheService.invalidateKbCache(targetKbId);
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

    private static void runAfterCommit(Runnable action) {
        if (TransactionSynchronizationManager.isSynchronizationActive()) {
            TransactionSynchronizationManager.registerSynchronization(new TransactionSynchronization() {
                @Override
                public void afterCommit() {
                    action.run();
                }
            });
        } else {
            action.run();
        }
    }
}
