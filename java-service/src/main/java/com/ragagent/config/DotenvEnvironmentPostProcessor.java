package com.ragagent.config;

import java.io.IOException;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.OptionalInt;
import java.util.Set;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.context.config.ConfigDataEnvironmentPostProcessor;
import org.springframework.boot.env.EnvironmentPostProcessor;
import org.springframework.core.Ordered;
import org.springframework.core.env.ConfigurableEnvironment;
import org.springframework.core.env.MapPropertySource;
import org.springframework.core.env.Profiles;

/**
 * 本地开发与 Python pydantic-settings 行为对齐：
 * 自动按最低优先级读取 ./.env 或 ../.env 中的项目白名单键（如 JWT_SECRET / INTERNAL_API_TOKEN），
 * 使 Java 与 Python 在本地分开启动时天然共享同一份 .env 配置；
 * - test profile 下自动跳过，避免干扰单元测试；
 * - 优先级低于 OS 环境变量与命令行参数，Docker / 生产部署显式传参始终优先；
 * - 仅加载白名单键，避免 .env 中的 DEBUG=true 等键触发 Spring Boot 调试报告。
 */
public class DotenvEnvironmentPostProcessor implements EnvironmentPostProcessor, Ordered {

    public static final String PROPERTY_SOURCE_NAME = "rag-dotenv";
    public static final String REDIS_DB_PROPERTY_SOURCE_NAME = "rag-redis-url-database";

    static final Set<String> ALLOWED_KEYS = Set.of(
            "ENV",
            "API_V1_PREFIX",
            "JWT_SECRET",
            "JWT_EXPIRE_MINUTES",
            "ACCESS_TOKEN_EXPIRE_MINUTES",
            "INTERNAL_API_TOKEN",
            "RAG_AI_BASE_URL",
            "JAVA_SERVER_PORT",
            "REDIS_URL",
            "STORAGE_BACKEND",
            "STORAGE_LOCAL_ROOT",
            "S3_ENDPOINT",
            "S3_ACCESS_KEY",
            "S3_SECRET_KEY",
            "S3_BUCKET",
            "RATE_LIMIT_PER_MINUTE",
            "QA_CACHE_TTL_SECONDS",
            "RAG_STATIC_DIR",
            "AGENT_ENABLED",
            "AGENT_LLM_BASE_URL",
            "AGENT_LLM_API_KEY",
            "DEEPSEEK_API_KEY",
            "AGENT_LLM_MODEL",
            "AGENT_MAX_STEPS",
            "AGENT_MAX_TOOL_CALLS",
            "AGENT_RUN_TIMEOUT_SECONDS",
            "AGENT_LLM_TIMEOUT_SECONDS",
            "AGENT_TOOL_TIMEOUT_SECONDS",
            "AGENT_DAILY_TOKEN_LIMIT"
    );

    @Override
    public int getOrder() {
        return ConfigDataEnvironmentPostProcessor.ORDER + 10;
    }

    @Override
    public void postProcessEnvironment(ConfigurableEnvironment environment, SpringApplication application) {
        if (environment.acceptsProfiles(Profiles.of("test"))) {
            return;
        }
        Path envFile = locateDotenv(Path.of("").toAbsolutePath().normalize());
        if (envFile != null) {
            Map<String, Object> parsed = parseDotenv(envFile);
            if (!parsed.isEmpty()) {
                environment.getPropertySources().addLast(new MapPropertySource(PROPERTY_SOURCE_NAME, parsed));
            }
        }
        applyRedisDatabaseFromUrl(environment);
    }

    /**
     * Spring Boot 的 spring.data.redis.url 默认不解析路径中的库号（如 /2、/15），
     * 这里在未显式配置 spring.data.redis.database 时自动从 REDIS_URL 补齐，与 Python redis-py 保持一致。
     */
    static void applyRedisDatabaseFromUrl(ConfigurableEnvironment environment) {
        if (environment.containsProperty("spring.data.redis.database")
                || environment.containsProperty("SPRING_DATA_REDIS_DATABASE")) {
            return;
        }
        String redisUrl = environment.getProperty("spring.data.redis.url");
        if (redisUrl == null || redisUrl.isBlank()) {
            redisUrl = environment.getProperty("REDIS_URL");
        }
        OptionalInt dbIndex = extractRedisDatabase(redisUrl);
        if (dbIndex.isPresent()) {
            environment.getPropertySources().addLast(
                    new MapPropertySource(REDIS_DB_PROPERTY_SOURCE_NAME, Map.of("spring.data.redis.database", dbIndex.getAsInt()))
            );
        }
    }

    static OptionalInt extractRedisDatabase(String redisUrl) {
        if (redisUrl == null || redisUrl.isBlank()) {
            return OptionalInt.empty();
        }
        try {
            URI uri = URI.create(redisUrl.trim());
            String path = uri.getPath();
            if (path == null || path.isBlank() || "/".equals(path)) {
                return OptionalInt.empty();
            }
            String segment = path.startsWith("/") ? path.substring(1) : path;
            int slash = segment.indexOf('/');
            if (slash >= 0) {
                segment = segment.substring(0, slash);
            }
            if (segment.isEmpty()) {
                return OptionalInt.empty();
            }
            int db = Integer.parseInt(segment);
            return db >= 0 ? OptionalInt.of(db) : OptionalInt.empty();
        } catch (IllegalArgumentException ex) {
            return OptionalInt.empty();
        }
    }

    static Path locateDotenv(Path workDir) {
        Path direct = workDir.resolve(".env");
        if (Files.isRegularFile(direct)) {
            return direct;
        }
        Path parent = workDir.getParent();
        if (parent != null) {
            Path parentEnv = parent.resolve(".env");
            if (Files.isRegularFile(parentEnv)) {
                return parentEnv;
            }
        }
        return null;
    }

    static Map<String, Object> parseDotenv(Path file) {
        Map<String, Object> result = new LinkedHashMap<>();
        List<String> lines;
        try {
            lines = Files.readAllLines(file, StandardCharsets.UTF_8);
        } catch (IOException ex) {
            return result;
        }
        for (String rawLine : lines) {
            String line = rawLine.trim();
            if (line.isEmpty() || line.startsWith("#")) {
                continue;
            }
            if (line.startsWith("export ")) {
                line = line.substring("export ".length()).trim();
            }
            int eq = line.indexOf('=');
            if (eq <= 0) {
                continue;
            }
            String key = line.substring(0, eq).trim();
            if (!ALLOWED_KEYS.contains(key)) {
                continue;
            }
            String value = parseValue(line.substring(eq + 1).trim());
            if (!value.isEmpty()) {
                result.put(key, value);
            }
        }
        return result;
    }

    private static String parseValue(String raw) {
        if (raw.length() >= 2 && (raw.startsWith("\"") || raw.startsWith("'"))) {
            char quote = raw.charAt(0);
            int closing = raw.indexOf(quote, 1);
            if (closing > 0) {
                String trailing = raw.substring(closing + 1).trim();
                if (trailing.isEmpty() || trailing.startsWith("#")) {
                    return raw.substring(1, closing);
                }
            }
        }
        int commentIdx = raw.indexOf(" #");
        if (commentIdx >= 0) {
            return raw.substring(0, commentIdx).trim();
        }
        return raw;
    }
}
