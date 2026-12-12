package com.ragagent.agent.tool;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;
import java.util.Iterator;
import java.util.Set;

/**
 * 工具参数校验与 JSON Schema 构造的小工具集。
 *
 * <p>不信任模型生成的参数：类型、范围、长度、枚举、未知字段都要校验；
 * 失败统一抛 {@link ToolArgumentException}。
 */
public final class ToolArgs {

    public static final ObjectMapper JSON = new ObjectMapper();

    private ToolArgs() {
    }

    public static ObjectNode schema() {
        ObjectNode node = JSON.createObjectNode();
        node.put("type", "object");
        node.putObject("properties");
        node.putArray("required");
        node.put("additionalProperties", false);
        return node;
    }

    public static ObjectNode prop(ObjectNode schema, String name, String type, String description) {
        ObjectNode p = ((ObjectNode) schema.get("properties")).putObject(name);
        p.put("type", type);
        p.put("description", description);
        return p;
    }

    public static void required(ObjectNode schema, String... names) {
        ArrayNode req = (ArrayNode) schema.get("required");
        for (String n : names) {
            req.add(n);
        }
    }

    public static void rejectUnknown(JsonNode args, Set<String> allowed) {
        Iterator<String> it = args.fieldNames();
        while (it.hasNext()) {
            String f = it.next();
            if (!allowed.contains(f)) {
                throw new ToolArgumentException("未知参数: " + truncate(f, 40));
            }
        }
    }

    public static String string(JsonNode args, String name, boolean required, int maxLen) {
        JsonNode v = args.get(name);
        if (v == null || v.isNull()) {
            if (required) {
                throw new ToolArgumentException("缺少必填参数: " + name);
            }
            return null;
        }
        if (!v.isTextual()) {
            throw new ToolArgumentException("参数 " + name + " 必须是字符串");
        }
        String s = v.asText().trim();
        if (s.isEmpty()) {
            if (required) {
                throw new ToolArgumentException("参数 " + name + " 不能为空");
            }
            return null;
        }
        if (s.length() > maxLen) {
            throw new ToolArgumentException("参数 " + name + " 长度不能超过 " + maxLen);
        }
        return s;
    }

    public static Long longValue(JsonNode args, String name, boolean required, long min, long max) {
        JsonNode v = args.get(name);
        if (v == null || v.isNull()) {
            if (required) {
                throw new ToolArgumentException("缺少必填参数: " + name);
            }
            return null;
        }
        long value;
        if (v.isIntegralNumber() && v.canConvertToLong()) {
            value = v.asLong();
        } else if (v.isTextual() && v.asText().trim().matches("-?\\d{1,18}")) {
            // 模型偶尔把数字写成字符串，严格匹配纯数字才接受
            value = Long.parseLong(v.asText().trim());
        } else {
            throw new ToolArgumentException("参数 " + name + " 必须是整数");
        }
        if (value < min || value > max) {
            throw new ToolArgumentException("参数 " + name + " 需在 " + min + "~" + max + " 之间");
        }
        return value;
    }

    public static String enumValue(JsonNode args, String name, Set<String> allowed) {
        String s = string(args, name, false, 32);
        if (s != null && !allowed.contains(s)) {
            throw new ToolArgumentException("参数 " + name + " 只能是 " + allowed);
        }
        return s;
    }

    public static String truncate(String s, int max) {
        if (s == null) {
            return null;
        }
        return s.length() <= max ? s : s.substring(0, max) + "…";
    }
}
