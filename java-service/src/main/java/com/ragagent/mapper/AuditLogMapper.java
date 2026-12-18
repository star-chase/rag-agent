package com.ragagent.mapper;

import com.baomidou.mybatisplus.core.mapper.BaseMapper;
import com.ragagent.entity.AuditLogEntity;
import org.apache.ibatis.annotations.Mapper;

@Mapper
public interface AuditLogMapper extends BaseMapper<AuditLogEntity> {
}
