package com.ragagent.config;

import static org.assertj.core.api.Assertions.assertThat;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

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
                UNKNOWN_KEY=should-ignore
                """,
                StandardCharsets.UTF_8
        );

        Map<String, Object> parsed = DotenvEnvironmentPostProcessor.parseDotenv(envFile);
        assertThat(parsed)
                .containsEntry("JWT_SECRET", "custom-local-jwt-secret-0123456789abcdef")
                .containsEntry("INTERNAL_API_TOKEN", "my-strong-token-value")
                .containsEntry("ENV", "dev")
                .doesNotContainKey("DEBUG")
                .doesNotContainKey("UNKNOWN_KEY");

        Path subDir = Files.createDirectory(tmpDir.resolve("java-service"));
        assertThat(DotenvEnvironmentPostProcessor.locateDotenv(subDir)).isEqualTo(envFile);
    }
}
