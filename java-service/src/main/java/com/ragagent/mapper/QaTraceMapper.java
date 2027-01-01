package com.ragagent.mapper;

import com.baomidou.mybatisplus.core.mapper.BaseMapper;
import com.ragagent.entity.QaTraceEntity;
import java.time.OffsetDateTime;
import java.util.List;
import org.apache.ibatis.annotations.Mapper;
import org.apache.ibatis.annotations.Param;
import org.apache.ibatis.annotations.Select;

@Mapper
public interface QaTraceMapper extends BaseMapper<QaTraceEntity> {

    @Select("""
            SELECT COALESCE(SUM(total_tokens), 0)
            FROM qa_traces
            WHERE user_id = #{userId} AND created_at >= #{since}
            """)
    long sumTotalTokensSince(@Param("userId") Long userId, @Param("since") OffsetDateTime since);

    @Select("""
            SELECT COALESCE(SUM(total_tokens), 0)
            FROM qa_traces
            WHERE user_id = #{userId} AND path = #{path} AND created_at >= #{since}
            """)
    long sumTotalTokensByPathSince(
            @Param("userId") Long userId,
            @Param("path") String path,
            @Param("since") OffsetDateTime since
    );

    @Select("""
            SELECT COALESCE(SUM(prompt_tokens), 0)
            FROM qa_traces
            WHERE user_id = #{userId} AND created_at >= #{since}
            """)
    long sumPromptTokensSince(@Param("userId") Long userId, @Param("since") OffsetDateTime since);

    @Select("""
            SELECT COALESCE(SUM(completion_tokens), 0)
            FROM qa_traces
            WHERE user_id = #{userId} AND created_at >= #{since}
            """)
    long sumCompletionTokensSince(@Param("userId") Long userId, @Param("since") OffsetDateTime since);

    @Select({
            "<script>",
            "SELECT t.id",
            "FROM qa_traces t",
            "<if test='rating != null and rating != \"\"'>",
            "INNER JOIN message_feedback f ON f.message_id = t.message_id AND f.user_id = t.user_id AND f.rating = #{rating}",
            "</if>",
            "WHERE t.user_id = #{userId}",
            "<if test='refused != null'>",
            "  AND t.refused = #{refused}",
            "</if>",
            "<if test='citationValid != null'>",
            "  AND t.citation_valid = #{citationValid}",
            "</if>",
            "<if test='fallbackUsed != null'>",
            "  AND t.fallback_used = #{fallbackUsed}",
            "</if>",
            "ORDER BY t.id DESC",
            "LIMIT #{limit}",
            "</script>"
    })
    List<Long> findFilteredIdsByUser(
            @Param("userId") Long userId,
            @Param("rating") String rating,
            @Param("refused") Boolean refused,
            @Param("citationValid") Boolean citationValid,
            @Param("fallbackUsed") Boolean fallbackUsed,
            @Param("limit") int limit
    );
}
