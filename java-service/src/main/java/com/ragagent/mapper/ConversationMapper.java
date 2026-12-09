package com.ragagent.mapper;

import com.baomidou.mybatisplus.core.mapper.BaseMapper;
import com.ragagent.entity.ConversationEntity;
import java.util.List;
import org.apache.ibatis.annotations.Mapper;
import org.apache.ibatis.annotations.Param;
import org.apache.ibatis.annotations.Select;

@Mapper
public interface ConversationMapper extends BaseMapper<ConversationEntity> {

    @Select("""
            SELECT id, user_id, knowledge_base_id, title, created_at, updated_at
            FROM conversations
            WHERE user_id = #{userId}
            ORDER BY id DESC
            LIMIT #{limit}
            """)
    List<ConversationEntity> findRecentByUserId(@Param("userId") Long userId, @Param("limit") int limit);
}
