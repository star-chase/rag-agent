package com.ragagent.mapper;

import com.baomidou.mybatisplus.core.mapper.BaseMapper;
import com.ragagent.entity.ChunkViewEntity;
import java.util.List;
import org.apache.ibatis.annotations.Mapper;
import org.apache.ibatis.annotations.Param;
import org.apache.ibatis.annotations.Select;

@Mapper
public interface ChunkMapper extends BaseMapper<ChunkViewEntity> {

    @Select("""
            SELECT id, document_id, knowledge_base_id, parent_id, seq, content
            FROM chunks
            WHERE document_id = #{docId}
            ORDER BY seq ASC
            """)
    List<ChunkViewEntity> findViewsByDocumentId(@Param("docId") Long docId);
}
