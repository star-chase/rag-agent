package com.ragagent.entity;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.sql.CallableStatement;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.sql.Types;
import java.util.Map;
import org.apache.ibatis.type.BaseTypeHandler;
import org.apache.ibatis.type.JdbcType;
import org.postgresql.PGConnection;
import org.postgresql.util.PGobject;

/**
 * 兼容 PostgreSQL JSONB 与 H2 测试库文本列的 Map<String, Object> 处理器。
 */
public class JsonbMapTypeHandler extends BaseTypeHandler<Map<String, Object>> {

    private static final ObjectMapper MAPPER = new ObjectMapper();
    private static final TypeReference<Map<String, Object>> MAP_TYPE = new TypeReference<>() {};

    @Override
    public void setParameter(
            PreparedStatement ps,
            int i,
            Map<String, Object> parameter,
            JdbcType jdbcType
    ) throws SQLException {
        if (parameter == null) {
            if (isPostgres(ps)) {
                PGobject pgObject = new PGobject();
                pgObject.setType("jsonb");
                pgObject.setValue(null);
                ps.setObject(i, pgObject);
            } else {
                ps.setNull(i, Types.VARCHAR);
            }
            return;
        }
        setNonNullParameter(ps, i, parameter, jdbcType);
    }

    @Override
    public void setNonNullParameter(
            PreparedStatement ps,
            int i,
            Map<String, Object> parameter,
            JdbcType jdbcType
    ) throws SQLException {
        String json;
        try {
            json = MAPPER.writeValueAsString(parameter);
        } catch (JsonProcessingException ex) {
            throw new SQLException("Failed to serialize JSONB map", ex);
        }
        if (isPostgres(ps)) {
            PGobject pgObject = new PGobject();
            pgObject.setType("jsonb");
            pgObject.setValue(json);
            ps.setObject(i, pgObject);
        } else {
            ps.setString(i, json);
        }
    }

    @Override
    public Map<String, Object> getNullableResult(ResultSet rs, String columnName) throws SQLException {
        return parse(rs.getString(columnName));
    }

    @Override
    public Map<String, Object> getNullableResult(ResultSet rs, int columnIndex) throws SQLException {
        return parse(rs.getString(columnIndex));
    }

    @Override
    public Map<String, Object> getNullableResult(CallableStatement cs, int columnIndex) throws SQLException {
        return parse(cs.getString(columnIndex));
    }

    private Map<String, Object> parse(String raw) throws SQLException {
        if (raw == null || raw.isBlank()) {
            return null;
        }
        try {
            return MAPPER.readValue(raw, MAP_TYPE);
        } catch (JsonProcessingException ex) {
            throw new SQLException("Failed to deserialize JSONB map", ex);
        }
    }

    private boolean isPostgres(PreparedStatement ps) {
        try {
            var connection = ps.getConnection();
            return connection != null && connection.isWrapperFor(PGConnection.class);
        } catch (SQLException ex) {
            return false;
        }
    }
}
