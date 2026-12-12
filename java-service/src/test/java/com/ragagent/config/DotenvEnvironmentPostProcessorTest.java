package com.ragagent.config;

import static org.assertj.core.api.Assertions.assertThat;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import java.util.OptionalInt;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.springframework.core.env.MapPropertySource;
import org.springframework.mock.env.MockEnvironment;

class DotenvEnvironmentPostProcessorTest {

    @Test
    void parsesAllowlistedKeysAndIgnoresUnrelatedSpringKeys(@TempDir Path tmpDir) throws IOException {
        Path envFile = tmpDir.resolve(".env");
        Files.writeString(
                envFile,
                """
                # comment line
                DEBUG=true
                JWT_SECRET="custom-local-jwt-secret-0123456789abcdef" # trailing comment
                export INTERNAL_API_TOKEN='my-strong-token-value'
                ENV=dev # inline comment
                AGENT_LLM_MODEL=deepseek-flash
                DEEPSEEK_API_KEY=sk-local-test-only
                AGENT_DAILY_TOKEN_LIMIT=50000
                UNKNOWN_KEY=should-ignore
                """,
                StandardCharsets.UTF_8
        );

        Map<String, Object> parsed = DotenvEnvironmentPostProcessor.parseDotenv(envFile);
        assertThat(parsed)
                .containsEntry("JWT_SECRET", "custom-local-jwt-secret-0123456789abcdef")
                .containsEntry("INTERNAL_API_TOKEN", "my-strong-token-value")
                .containsEntry("ENV", "dev")
                .containsEntry("AGENT_LLM_MODEL", "deepseek-flash")
                .containsEntry("DEEPSEEK_API_KEY", "sk-local-test-only")
                .containsEntry("AGENT_DAILY_TOKEN_LIMIT", "50000")
                .doesNotContainKey("DEBUG")
                .doesNotContainKey("UNKNOWN_KEY");

        Path subDir = Files.createDirectory(tmpDir.resolve("java-service"));
        assertThat(DotenvEnvironmentPostProcessor.locateDotenv(subDir)).isEqualTo(envFile);
    }

    @Test
    void extractsAndAppliesRedisDatabaseFromRedisUrlWithoutOverridingExplicitConfig() {
        assertThat(DotenvEnvironmentPostProcessor.extractRedisDatabase("redis://localhost:6379/15"))
                .isEqualTo(OptionalInt.of(15));
        assertThat(DotenvEnvironmentPostProcessor.extractRedisDatabase("rediss://:secret@redis.internal:6380/2?timeout=5s"))
                .isEqualTo(OptionalInt.of(2));
        assertThat(DotenvEnvironmentPostProcessor.extractRedisDatabase("redis://localhost:6379"))
                .isEmpty();
        assertThat(DotenvEnvironmentPostProcessor.extractRedisDatabase("redis://localhost:6379/"))
                .isEmpty();
        assertThat(DotenvEnvironmentPostProcessor.extractRedisDatabase("redis://localhost:6379/not-a-db"))
                .isEmpty();

        MockEnvironment envFromUrl = new MockEnvironment()
                .withProperty("spring.data.redis.url", "redis://localhost:6379/11");
        DotenvEnvironmentPostProcessor.applyRedisDatabaseFromUrl(envFromUrl);
        assertThat(envFromUrl.getProperty("spring.data.redis.database", Integer.class)).isEqualTo(11);

        MockEnvironment envExplicit = new MockEnvironment()
                .withProperty("spring.data.redis.url", "redis://localhost:6379/11")
                .withProperty("spring.data.redis.database", "3");
        DotenvEnvironmentPostProcessor.applyRedisDatabaseFromUrl(envExplicit);
        assertThat(envExplicit.getProperty("spring.data.redis.database", Integer.class)).isEqualTo(3);

        MockEnvironment envExplicitUpper = new MockEnvironment();
        envExplicitUpper.getPropertySources().addFirst(new MapPropertySource("env", Map.of(
                "REDIS_URL", "redis://localhost:6379/11",
                "SPRING_DATA_REDIS_DATABASE", "4"
        )));
        DotenvEnvironmentPostProcessor.applyRedisDatabaseFromUrl(envExplicitUpper);
        assertThat(envExplicitUpper.getPropertySources().contains(DotenvEnvironmentPostProcessor.REDIS_DB_PROPERTY_SOURCE_NAME))
                .isFalse();
    }
}
