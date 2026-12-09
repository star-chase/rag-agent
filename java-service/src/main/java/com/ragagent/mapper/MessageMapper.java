package com.ragagent.mapper;

import com.baomidou.mybatisplus.core.mapper.BaseMapper;
import com.ragagent.entity.MessageEntity;
import java.util.List;
import org.apache.ibatis.annotations.Mapper;
import org.apache.ibatis.annotations.Param;
import org.apache.ibatis.annotations.Select;

@Mapper
public interface MessageMapper extends BaseMapper<MessageEntity> {

    @Select("""
            SELECT id, role, content
            FROM messages
            WHERE conversation_id = #{convId}
            ORDER BY id DESC
            LIMIT #{limit}
            """)
    List<MessageEntity> findRecentHistoryByConversationId(@Param("convId") Long convId, @Param("limit") int limit);
}
