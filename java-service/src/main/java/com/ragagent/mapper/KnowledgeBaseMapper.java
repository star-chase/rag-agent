package com.ragagent.mapper;

import com.baomidou.mybatisplus.core.mapper.BaseMapper;
import com.ragagent.dto.KnowledgeBaseDtos.KnowledgeBaseWithStats;
import com.ragagent.entity.KnowledgeBaseEntity;
import java.util.List;
import org.apache.ibatis.annotations.Mapper;
import org.apache.ibatis.annotations.Param;
import org.apache.ibatis.annotations.Select;

@Mapper
public interface KnowledgeBaseMapper extends BaseMapper<KnowledgeBaseEntity> {

    @Select("""
            SELECT kb.id, kb.name, kb.description, kb.owner_id, kb.created_at, kb.updated_at,
                   COUNT(d.id) AS document_count,
                   COALESCE(SUM(CASE WHEN d.status = 'ready' THEN 1 ELSE 0 END), 0) AS ready_count
            FROM knowledge_bases kb
            LEFT JOIN documents d ON d.knowledge_base_id = kb.id
            WHERE kb.owner_id = #{ownerId}
            GROUP BY kb.id, kb.name, kb.description, kb.owner_id, kb.created_at, kb.updated_at
            ORDER BY kb.id DESC
            """)
    List<KnowledgeBaseWithStats> listWithStats(@Param("ownerId") Long ownerId);
}
