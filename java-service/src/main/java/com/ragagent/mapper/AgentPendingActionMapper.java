package com.ragagent.mapper;

import com.baomidou.mybatisplus.core.mapper.BaseMapper;
import com.ragagent.entity.AgentPendingActionEntity;
import org.apache.ibatis.annotations.Mapper;
import org.apache.ibatis.annotations.Param;
import org.apache.ibatis.annotations.Select;

@Mapper
public interface AgentPendingActionMapper extends BaseMapper<AgentPendingActionEntity> {

    /** 行锁读取：同一 action 的并发确认在此串行化（第二个请求会看到 executed 并走幂等重放）。 */
    @Select("""
            SELECT id, action_token, user_id, conversation_id, agent_run_id, tool_name, resource_type,
                   resource_id, status, result_message, expires_at, executed_at, created_at, updated_at
            FROM agent_pending_actions
            WHERE action_token = #{token} AND user_id = #{userId}
            FOR UPDATE
            """)
    AgentPendingActionEntity selectOwnedForUpdate(@Param("token") String token, @Param("userId") Long userId);
}
