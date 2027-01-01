package com.ragagent.mapper;

import com.baomidou.mybatisplus.core.mapper.BaseMapper;
import com.ragagent.entity.OutboxEventEntity;
import java.time.OffsetDateTime;
import java.util.List;
import org.apache.ibatis.annotations.Mapper;
import org.apache.ibatis.annotations.Param;
import org.apache.ibatis.annotations.Select;
import org.apache.ibatis.annotations.Update;

@Mapper
public interface OutboxEventMapper extends BaseMapper<OutboxEventEntity> {

    /** PostgreSQL 并发安全扫描：FOR UPDATE SKIP LOCKED 保证多副本不重复抢占同一批事件。 */
    @Select("""
            SELECT id
            FROM outbox_events
            WHERE status = 'pending' AND next_retry_at <= #{now}
            ORDER BY id ASC
            LIMIT #{limit}
            FOR UPDATE SKIP LOCKED
            """)
    List<Long> findDuePendingIdsPostgres(@Param("now") OffsetDateTime now, @Param("limit") int limit);

    /** H2 兼容回落扫描（H2 不完全支持 SKIP LOCKED 语法）。 */
    @Select("""
            SELECT id
            FROM outbox_events
            WHERE status = 'pending' AND next_retry_at <= #{now}
            ORDER BY id ASC
            LIMIT #{limit}
            FOR UPDATE
            """)
    List<Long> findDuePendingIdsStandard(@Param("now") OffsetDateTime now, @Param("limit") int limit);

    @Update("""
            UPDATE outbox_events
            SET status = 'processing', locked_at = #{lockedAt}, updated_at = CURRENT_TIMESTAMP
            WHERE id = #{id} AND status = 'pending'
            """)
    int claimPendingById(@Param("id") Long id, @Param("lockedAt") OffsetDateTime lockedAt);

    /** 回收僵尸锁：若某实例抢占为 processing 后崩溃，超时自动释放回 pending 重新派发。 */
    @Update("""
            UPDATE outbox_events
            SET status = 'pending', locked_at = NULL, next_retry_at = CURRENT_TIMESTAMP, updated_at = CURRENT_TIMESTAMP
            WHERE status = 'processing' AND locked_at IS NOT NULL AND locked_at < #{staleBefore}
            """)
    int recoverStaleProcessing(@Param("staleBefore") OffsetDateTime staleBefore);

    @Select("SELECT COUNT(*) FROM outbox_events WHERE status = #{status}")
    long countByStatus(@Param("status") String status);
}
