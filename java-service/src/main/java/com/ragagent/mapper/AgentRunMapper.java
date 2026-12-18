package com.ragagent.mapper;

import com.baomidou.mybatisplus.core.mapper.BaseMapper;
import com.ragagent.entity.AgentRunEntity;
import java.time.OffsetDateTime;
import org.apache.ibatis.annotations.Mapper;
import org.apache.ibatis.annotations.Param;
import org.apache.ibatis.annotations.Select;

@Mapper
public interface AgentRunMapper extends BaseMapper<AgentRunEntity> {

    @Select("SELECT COALESCE(SUM(total_tokens), 0) FROM agent_runs WHERE user_id = #{userId} AND created_at >= #{since}")
    long sumTotalTokensSince(@Param("userId") Long userId, @Param("since") OffsetDateTime since);
}
