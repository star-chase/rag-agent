package com.ragagent.mapper;

import com.baomidou.mybatisplus.core.mapper.BaseMapper;
import com.ragagent.entity.MessageFeedbackEntity;
import java.util.List;
import org.apache.ibatis.annotations.Mapper;
import org.apache.ibatis.annotations.Param;
import org.apache.ibatis.annotations.Select;

@Mapper
public interface MessageFeedbackMapper extends BaseMapper<MessageFeedbackEntity> {

    @Select("""
            SELECT *
            FROM message_feedback
            WHERE message_id = #{messageId} AND user_id = #{userId}
            LIMIT 1
            """)
    MessageFeedbackEntity findByMessageAndUser(
            @Param("messageId") Long messageId,
            @Param("userId") Long userId
    );

    @Select({
            "<script>",
            "SELECT * FROM message_feedback",
            "WHERE user_id = #{userId} AND message_id IN",
            "<foreach collection='messageIds' item='mid' open='(' separator=',' close=')'>",
            "  #{mid}",
            "</foreach>",
            "</script>"
    })
    List<MessageFeedbackEntity> findByUserAndMessageIds(
            @Param("userId") Long userId,
            @Param("messageIds") List<Long> messageIds
    );
}
