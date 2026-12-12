package com.ragagent.mapper;

import com.baomidou.mybatisplus.core.mapper.BaseMapper;
import com.ragagent.entity.DocumentEntity;
import java.util.List;
import org.apache.ibatis.annotations.Mapper;
import org.apache.ibatis.annotations.Param;
import org.apache.ibatis.annotations.Select;

@Mapper
public interface DocumentMapper extends BaseMapper<DocumentEntity> {

    @Select("""
            SELECT d.id, d.knowledge_base_id, d.filename, d.storage_key, d.file_type,
                   d.file_size, d.status, d.error_message, d.chunk_count, d.created_at, d.updated_at
            FROM documents d
            INNER JOIN knowledge_bases kb ON kb.id = d.knowledge_base_id
            WHERE d.id = #{docId} AND kb.owner_id = #{ownerId}
            """)
    DocumentEntity findOwnedById(@Param("docId") Long docId, @Param("ownerId") Long ownerId);

    /** 行锁读取文档：Agent 确认重试摄入时与状态变更、审计写入处于同一事务，避免并发重复重试。 */
    @Select("""
            SELECT id, knowledge_base_id, filename, storage_key, file_type,
                   file_size, status, error_message, chunk_count, created_at, updated_at
            FROM documents
            WHERE id = #{docId}
            FOR UPDATE
            """)
    DocumentEntity selectByIdForUpdate(@Param("docId") Long docId);

    @Select("SELECT storage_key FROM documents WHERE knowledge_base_id = #{kbId}")
    List<String> findStorageKeysByKbId(@Param("kbId") Long kbId);
}
