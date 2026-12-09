package com.ragagent.security;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.ragagent.common.ApiException;
import com.ragagent.config.RagProperties;
import com.ragagent.entity.UserEntity;
import com.ragagent.storage.StorageService;
import org.junit.jupiter.api.Test;
import org.springframework.http.HttpStatus;
import org.springframework.mock.web.MockFilterChain;
import org.springframework.mock.web.MockHttpServletRequest;
import org.springframework.mock.web.MockHttpServletResponse;
import org.springframework.security.crypto.bcrypt.BCryptPasswordEncoder;
import org.springframework.security.crypto.bcrypt.BCryptPasswordEncoder.BCryptVersion;

class AuthCryptoCompatibilityTest {

    // 由项目 Python bcrypt.hashpw(b"demo12345", bcrypt.gensalt(12)) 实际生成的测试向量
    private static final String PYTHON_BCRYPT_HASH =
            "$2b$12$4cnBTRsWGtC9mUyEmC1HZOAnd5ARkL.PRfq2/3fMeoTJrDu1nV7Ua";

    @Test
    void bcryptVerifiesPython2bLegacy2aAndJavaGeneratedHashes() {
        PasswordService service = new PasswordService();
        assertThat(service.verify("demo12345", PYTHON_BCRYPT_HASH)).isTrue();
        assertThat(service.verify("wrong-pass", PYTHON_BCRYPT_HASH)).isFalse();

        // N13: 兼容旧版 Java 生成的 $2a$12$ 哈希与当前统一的 $2b$12$ 哈希
        String legacy2aHash = new BCryptPasswordEncoder(BCryptVersion.$2A, 12).encode("legacy12345");
        assertThat(legacy2aHash).startsWith("$2a$12$");
        assertThat(service.verify("legacy12345", legacy2aHash)).isTrue();
        assertThat(service.verify("wrong-pass", legacy2aHash)).isFalse();

        String javaHash = service.hash("password123");
        assertThat(javaHash).startsWith("$2b$12$");
        assertThat(service.verify("password123", javaHash)).isTrue();
        assertThat(service.verify("password124", javaHash)).isFalse();
    }

    @Test
    void jwtWorksWithShortDevSecretCompatibleWithPyJwt() {
        RagProperties props = new RagProperties();
        props.getJwt().setSecret("please-change-me");
        props.getJwt().setExpireMinutes(60);

        JwtService jwtService = new JwtService(props);
        String token = jwtService.createAccessToken(42L);
        assertThat(jwtService.parseUserId(token)).isEqualTo(42L);

        assertThatThrownBy(() -> jwtService.parseUserId(token + "tampered"))
                .isInstanceOf(ApiException.class)
                .extracting("status")
                .isEqualTo(HttpStatus.UNAUTHORIZED);
    }

    @Test
    void defaultJwtSecretMatchesPythonAndEnvExample() {
        RagProperties props = new RagProperties();
        assertThat(props.getJwt().getSecret()).isEqualTo("please-change-me-to-a-long-random-string");
    }

    @Test
    void nonTestEnvironmentsRequireStrongInternalApiToken() {
        RagProperties testProps = new RagProperties();
        testProps.setEnv("test");
        testProps.validateSecurityConfig();

        // N1: 即便 ENV 仍是默认 dev（部署时漏改 ENV=prod），也必须配置强随机 token，禁止空值或旧默认令牌
        RagProperties devEmpty = new RagProperties();
        devEmpty.setEnv("dev");
        assertThatThrownBy(devEmpty::validateSecurityConfig)
                .isInstanceOf(IllegalStateException.class)
                .hasMessageContaining("INTERNAL_API_TOKEN");

        RagProperties devPublicDefault = new RagProperties();
        devPublicDefault.setEnv("dev");
        devPublicDefault.getAi().setInternalToken("rag-internal-dev-token");
        assertThatThrownBy(devPublicDefault::validateSecurityConfig)
                .isInstanceOf(IllegalStateException.class)
                .hasMessageContaining("INTERNAL_API_TOKEN");

        RagProperties prodShort = new RagProperties();
        prodShort.setEnv("staging");
        prodShort.getAi().setInternalToken("short-secret-12345");
        assertThatThrownBy(prodShort::validateSecurityConfig)
                .isInstanceOf(IllegalStateException.class);

        RagProperties prodLowEntropy = new RagProperties();
        prodLowEntropy.setEnv("prod");
        prodLowEntropy.getAi().setInternalToken("a".repeat(40));
        assertThatThrownBy(prodLowEntropy::validateSecurityConfig)
                .isInstanceOf(IllegalStateException.class);

        RagProperties devStrong = new RagProperties();
        devStrong.setEnv("dev");
        devStrong.getAi().setInternalToken("dev-strong-internal-secret-9f8e7d6c5b4a");
        devStrong.validateSecurityConfig();

        // N4: 非开发环境（prod/staging）也拒绝默认或弱 JWT_SECRET
        RagProperties prodDefaultJwt = new RagProperties();
        prodDefaultJwt.setEnv("prod");
        prodDefaultJwt.getAi().setInternalToken("prod-internal-secret-9f8e7d6c5b4a3210");
        assertThatThrownBy(prodDefaultJwt::validateSecurityConfig)
                .isInstanceOf(IllegalStateException.class)
                .hasMessageContaining("JWT_SECRET");

        RagProperties stagingShortJwt = new RagProperties();
        stagingShortJwt.setEnv("staging");
        stagingShortJwt.getAi().setInternalToken("prod-internal-secret-9f8e7d6c5b4a3210");
        stagingShortJwt.getJwt().setSecret("too-short-jwt");
        assertThatThrownBy(stagingShortJwt::validateSecurityConfig)
                .isInstanceOf(IllegalStateException.class)
                .hasMessageContaining("JWT_SECRET");

        RagProperties prodStrong = new RagProperties();
        prodStrong.setEnv("prod");
        prodStrong.getAi().setInternalToken("prod-internal-secret-9f8e7d6c5b4a3210");
        prodStrong.getJwt().setSecret("prod-jwt-secret-key-0123456789abcdef");
        prodStrong.validateSecurityConfig();
    }

    @Test
    void userEntityIgnoresHashedPasswordDuringJsonSerialization() throws Exception {
        UserEntity user = new UserEntity();
        user.setId(7L);
        user.setEmail("safe@example.com");
        user.setName("SafeUser");
        user.setHashedPassword("$2b$12$secret-hash-must-not-leak");

        String json = new ObjectMapper().writeValueAsString(user);
        assertThat(json).contains("safe@example.com");
        assertThat(json).doesNotContain("secret-hash-must-not-leak");
        assertThat(json).doesNotContain("hashedPassword");
    }

    @Test
    void requestIdFilterSanitizesUntrustedHeaderAndStorageKeyStripsTraversal() throws Exception {
        RequestIdFilter filter = new RequestIdFilter();
        MockHttpServletRequest badReq = new MockHttpServletRequest();
        badReq.addHeader(RequestIdFilter.HEADER_NAME, "bad\r\nInjected: 1");
        MockHttpServletResponse badRes = new MockHttpServletResponse();
        filter.doFilter(badReq, badRes, new MockFilterChain());
        assertThat(badRes.getHeader(RequestIdFilter.HEADER_NAME)).matches("^[a-f0-9]{16}$");

        String key = StorageService.makeStorageKey(9L, "../../etc/passwd\r\n.txt");
        assertThat(key).startsWith("kb/9/").doesNotContain("..").doesNotContain("\r").doesNotContain("\n");
    }
}
