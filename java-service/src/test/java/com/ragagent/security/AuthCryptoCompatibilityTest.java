package com.ragagent.security;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import com.ragagent.common.ApiException;
import com.ragagent.config.RagProperties;
import org.junit.jupiter.api.Test;
import org.springframework.http.HttpStatus;

class AuthCryptoCompatibilityTest {

    // 由项目 Python bcrypt.hashpw(b"demo12345", bcrypt.gensalt(12)) 实际生成的测试向量
    private static final String PYTHON_BCRYPT_HASH =
            "$2b$12$4cnBTRsWGtC9mUyEmC1HZOAnd5ARkL.PRfq2/3fMeoTJrDu1nV7Ua";

    @Test
    void bcryptVerifiesPythonGeneratedHashAndJavaHash() {
        PasswordService service = new PasswordService();
        assertThat(service.verify("demo12345", PYTHON_BCRYPT_HASH)).isTrue();
        assertThat(service.verify("wrong-pass", PYTHON_BCRYPT_HASH)).isFalse();

        String javaHash = service.hash("password123");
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
}
