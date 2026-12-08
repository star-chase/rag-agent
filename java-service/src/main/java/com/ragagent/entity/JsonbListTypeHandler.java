package com.ragagent.entity;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.sql.CallableStatement;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.sql.Types;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import org.apache.ibatis.type.BaseTypeHandler;
import org.apache.ibatis.type.JdbcType;
import org.postgresql.util.PGobject;

/**
 * 兼容 PostgreSQL JSONB 与 H2 测试库文本列的 List<Map<String, Object>> 处理器。
 */
public class JsonbListTypeHandler extends BaseTypeHandler<List<Map<String, Object>>> {

    private static final ObjectMapper MAPPER = new ObjectMapper();
    private static final TypeReference<List<Map<String, Object>>> LIST_TYPE = new TypeReference<>() {};

    @Override
    public void setParameter(
            PreparedStatement ps,
            int i,
            List<Map<String, Object>> parameter,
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
            List<Map<String, Object>> parameter,
            JdbcType jdbcType
    ) throws SQLException {
        String json;
        try {
            json = MAPPER.writeValueAsString(parameter);
        } catch (JsonProcessingException ex) {
            throw new SQLException("Failed to serialize JSONB list", ex);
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
    public List<Map<String, Object>> getNullableResult(ResultSet rs, String columnName) throws SQLException {
        return parse(rs.getString(columnName));
    }

    @Override
    public List<Map<String, Object>> getNullableResult(ResultSet rs, int columnIndex) throws SQLException {
        return parse(rs.getString(columnIndex));
    }

    @Override
    public List<Map<String, Object>> getNullableResult(CallableStatement cs, int columnIndex) throws SQLException {
        return parse(cs.getString(columnIndex));
    }

    private List<Map<String, Object>> parse(String raw) throws SQLException {
        if (raw == null || raw.isBlank()) {
            return null;
        }
        try {
            return MAPPER.readValue(raw, LIST_TYPE);
        } catch (JsonProcessingException ex) {
            throw new SQLException("Failed to deserialize JSONB list", ex);
        }
    }

    private boolean isPostgres(PreparedStatement ps) {
        try {
            String product = ps.getConnection().getMetaData().getDatabaseProductName();
            return product != null && product.toLowerCase(Locale.ROOT).contains("postgresql");
        } catch (SQLException ex) {
            return false;
        }
    }
}
