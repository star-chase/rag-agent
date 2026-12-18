package com.ragagent.mapper;

import com.baomidou.mybatisplus.core.mapper.BaseMapper;
import com.ragagent.entity.AgentPendingActionEntity;
import java.time.OffsetDateTime;
import org.apache.ibatis.annotations.Mapper;
import org.apache.ibatis.annotations.Param;
import org.apache.ibatis.annotations.Select;
import org.apache.ibatis.annotations.Update;

@Mapper
public interface AgentPendingActionMapper extends BaseMapper<AgentPendingActionEntity> {

    /** 行锁读取：同一 action 的并发确认在此串行化（第二个请求会看到 executed/failed 并走幂等重放）。 */
    @Select("""
            SELECT id, action_token, user_id, conversation_id, agent_run_id, tool_name, resource_type,
                   resource_id, status, result_message, expires_at, executed_at, created_at, updated_at
            FROM agent_pending_actions
            WHERE action_token = #{token} AND user_id = #{userId}
            FOR UPDATE
            """)
    AgentPendingActionEntity selectOwnedForUpdate(@Param("token") String token, @Param("userId") Long userId);

    /** 单条条件更新清理已过期但仍为 pending 的提议，避免先查后逐条更新。 */
    @Update("""
            UPDATE agent_pending_actions
            SET status = 'expired', updated_at = #{now}
            WHERE user_id = #{userId}
              AND tool_name = #{toolName}
              AND resource_id = #{resourceId}
              AND status = 'pending'
              AND expires_at <= #{now}
            """)
    int expireStale(
            @Param("userId") Long userId,
            @Param("toolName") String toolName,
            @Param("resourceId") Long resourceId,
            @Param("now") OffsetDateTime now
    );
}
