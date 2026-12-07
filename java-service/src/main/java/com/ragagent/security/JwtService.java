package com.ragagent.security;

import com.auth0.jwt.JWT;
import com.auth0.jwt.JWTVerifier;
import com.auth0.jwt.algorithms.Algorithm;
import com.auth0.jwt.exceptions.JWTVerificationException;
import com.auth0.jwt.interfaces.DecodedJWT;
import com.ragagent.common.ApiException;
import com.ragagent.config.RagProperties;
import java.time.Instant;
import java.time.temporal.ChronoUnit;
import org.springframework.stereotype.Service;

@Service
public class JwtService {

    private final Algorithm algorithm;
    private final JWTVerifier verifier;
    private final long expireMinutes;

    public JwtService(RagProperties properties) {
        this.algorithm = Algorithm.HMAC256(properties.getJwt().getSecret());
        this.verifier = JWT.require(this.algorithm).build();
        this.expireMinutes = properties.getJwt().getExpireMinutes();
    }

    public String createAccessToken(Long userId) {
        Instant now = Instant.now();
        Instant expiresAt = now.plus(expireMinutes, ChronoUnit.MINUTES);
        return JWT.create()
                .withSubject(String.valueOf(userId))
                .withIssuedAt(now)
                .withExpiresAt(expiresAt)
                .sign(algorithm);
    }

    public Long parseUserId(String token) {
        try {
            DecodedJWT decoded = verifier.verify(token);
            String sub = decoded.getSubject();
            if (sub == null || sub.isBlank()) {
                throw ApiException.unauthorized("无效或过期的凭证");
            }
            return Long.parseLong(sub);
        } catch (JWTVerificationException | NumberFormatException ex) {
            throw ApiException.unauthorized("无效或过期的凭证");
        }
    }
}
