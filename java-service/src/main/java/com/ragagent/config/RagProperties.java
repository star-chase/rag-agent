package com.ragagent.config;

import jakarta.annotation.PostConstruct;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import org.springframework.boot.context.properties.ConfigurationProperties;

@ConfigurationProperties(prefix = "rag")
public class RagProperties {

    public static final String DEFAULT_DEV_JWT_SECRET = "please-change-me-to-a-long-random-string";
    public static final String FORBIDDEN_DEV_INTERNAL_TOKEN = "rag-internal-dev-token";
    public static final int MIN_INTERNAL_TOKEN_LENGTH = 32;
    public static final int MIN_INTERNAL_TOKEN_UNIQUE_CHARS = 8;
    public static final int MIN_JWT_SECRET_LENGTH = 32;
    public static final int MIN_JWT_SECRET_UNIQUE_CHARS = 8;
    private static final Set<String> TEST_ENVS = Set.of("test");
    private static final Set<String> DEV_ENVS = Set.of("dev", "development", "local", "test");
    private static final Set<String> FORBIDDEN_JWT_SECRETS = Set.of(DEFAULT_DEV_JWT_SECRET, "please-change-me");

    private String env = "dev";
    private String apiV1Prefix = "/api/v1";
    private List<String> corsOrigins = List.of("http://localhost:5173", "http://localhost:3000", "http://localhost:8080");
    private Jwt jwt = new Jwt();
    private Ai ai = new Ai();
    private Storage storage = new Storage();
    private int rateLimitPerMinute = 30;
    private long cacheTtlSeconds = 3600;
    private String staticDir = "../app/static";
    private Observability observability = new Observability();
    private Outbox outbox = new Outbox();
    private Budget budget = new Budget();
    private Guardrail guardrail = new Guardrail();

    @PostConstruct
    public void validateSecurityConfig() {
        String envName = env == null ? "" : env.trim().toLowerCase(Locale.ROOT);
        if (TEST_ENVS.contains(envName)) {
            return;
        }
        String token = (ai != null && ai.getInternalToken() != null) ? ai.getInternalToken().trim() : "";
        long distinctChars = token.chars().distinct().count();
        if (token.isEmpty()
                || FORBIDDEN_DEV_INTERNAL_TOKEN.equalsIgnoreCase(token)
                || token.length() < MIN_INTERNAL_TOKEN_LENGTH
                || distinctChars < MIN_INTERNAL_TOKEN_UNIQUE_CHARS) {
            throw new IllegalStateException(
                    "必须配置足够强的 INTERNAL_API_TOKEN（ENV=" + env
                            + "，不可为空或已知弱默认值，长度至少 " + MIN_INTERNAL_TOKEN_LENGTH
                            + " 字符且包含至少 " + MIN_INTERNAL_TOKEN_UNIQUE_CHARS
                            + " 个不同字符；可用 openssl rand -hex 32 生成）"
            );
        }
        if (!DEV_ENVS.contains(envName)) {
            String jwtSecret = (jwt != null && jwt.getSecret() != null) ? jwt.getSecret().trim() : "";
            long jwtDistinct = jwtSecret.chars().distinct().count();
            if (jwtSecret.isEmpty()
                    || FORBIDDEN_JWT_SECRETS.contains(jwtSecret.toLowerCase(Locale.ROOT))
                    || jwtSecret.length() < MIN_JWT_SECRET_LENGTH
                    || jwtDistinct < MIN_JWT_SECRET_UNIQUE_CHARS) {
                throw new IllegalStateException(
                        "非开发环境（ENV=" + env + "）必须配置足够强的 JWT_SECRET"
                                + "（不可为空或默认占位符，长度至少 " + MIN_JWT_SECRET_LENGTH
                                + " 字符且包含至少 " + MIN_JWT_SECRET_UNIQUE_CHARS
                                + " 个不同字符；可用 openssl rand -hex 32 生成）"
                );
            }
        }
    }

    public String getEnv() {
        return env;
    }

    public void setEnv(String env) {
        this.env = env;
    }

    public String getApiV1Prefix() {
        return apiV1Prefix;
    }

    public void setApiV1Prefix(String apiV1Prefix) {
        this.apiV1Prefix = apiV1Prefix;
    }

    public List<String> getCorsOrigins() {
        return corsOrigins;
    }

    public void setCorsOrigins(List<String> corsOrigins) {
        this.corsOrigins = corsOrigins;
    }

    public Jwt getJwt() {
        return jwt;
    }

    public void setJwt(Jwt jwt) {
        this.jwt = jwt;
    }

    public Ai getAi() {
        return ai;
    }

    public void setAi(Ai ai) {
        this.ai = ai;
    }

    public Storage getStorage() {
        return storage;
    }

    public void setStorage(Storage storage) {
        this.storage = storage;
    }

    public int getRateLimitPerMinute() {
        return rateLimitPerMinute;
    }

    public void setRateLimitPerMinute(int rateLimitPerMinute) {
        this.rateLimitPerMinute = rateLimitPerMinute;
    }

    public long getCacheTtlSeconds() {
        return cacheTtlSeconds;
    }

    public void setCacheTtlSeconds(long cacheTtlSeconds) {
        this.cacheTtlSeconds = cacheTtlSeconds;
    }

    public String getStaticDir() {
        return staticDir;
    }

    public void setStaticDir(String staticDir) {
        this.staticDir = staticDir;
    }

    public Observability getObservability() {
        return observability;
    }

    public void setObservability(Observability observability) {
        this.observability = observability;
    }

    public Outbox getOutbox() {
        return outbox;
    }

    public void setOutbox(Outbox outbox) {
        this.outbox = outbox;
    }

    public Budget getBudget() {
        return budget;
    }

    public void setBudget(Budget budget) {
        this.budget = budget;
    }

    public Guardrail getGuardrail() {
        return guardrail;
    }

    public void setGuardrail(Guardrail guardrail) {
        this.guardrail = guardrail;
    }

    public static class Observability {
        /** 非 dev/test 环境下默认要求 /actuator/prometheus 携带 X-Internal-Token。 */
        private Boolean metricsRequireInternalToken;

        public boolean isMetricsAuthRequired(String env) {
            if (metricsRequireInternalToken != null) {
                return metricsRequireInternalToken;
            }
            String envName = env == null ? "" : env.trim().toLowerCase(Locale.ROOT);
            return !DEV_ENVS.contains(envName);
        }

        public Boolean getMetricsRequireInternalToken() {
            return metricsRequireInternalToken;
        }

        public void setMetricsRequireInternalToken(Boolean metricsRequireInternalToken) {
            this.metricsRequireInternalToken = metricsRequireInternalToken;
        }
    }

    public static class Outbox {
        private boolean enabled = true;
        private boolean schedulerEnabled = true;
        private long pollIntervalMs = 2000;
        private int batchSize = 20;
        private int maxAttempts = 5;
        private long baseBackoffSeconds = 5;
        private long maxBackoffSeconds = 300;
        private long staleLockSeconds = 60;

        public boolean isEnabled() {
            return enabled;
        }

        public void setEnabled(boolean enabled) {
            this.enabled = enabled;
        }

        public boolean isSchedulerEnabled() {
            return schedulerEnabled;
        }

        public void setSchedulerEnabled(boolean schedulerEnabled) {
            this.schedulerEnabled = schedulerEnabled;
        }

        public long getPollIntervalMs() {
            return pollIntervalMs;
        }

        public void setPollIntervalMs(long pollIntervalMs) {
            this.pollIntervalMs = pollIntervalMs;
        }

        public int getBatchSize() {
            return batchSize;
        }

        public void setBatchSize(int batchSize) {
            this.batchSize = batchSize;
        }

        public int getMaxAttempts() {
            return maxAttempts;
        }

        public void setMaxAttempts(int maxAttempts) {
            this.maxAttempts = maxAttempts;
        }

        public long getBaseBackoffSeconds() {
            return baseBackoffSeconds;
        }

        public void setBaseBackoffSeconds(long baseBackoffSeconds) {
            this.baseBackoffSeconds = baseBackoffSeconds;
        }

        public long getMaxBackoffSeconds() {
            return maxBackoffSeconds;
        }

        public void setMaxBackoffSeconds(long maxBackoffSeconds) {
            this.maxBackoffSeconds = maxBackoffSeconds;
        }

        public long getStaleLockSeconds() {
            return staleLockSeconds;
        }

        public void setStaleLockSeconds(long staleLockSeconds) {
            this.staleLockSeconds = staleLockSeconds;
        }
    }

    public static class Budget {
        /** 统一每日 Token 预算（<=0 时回落至 rag.agent.daily-token-limit）。 */
        private long dailyTokenLimit = 0;
        private double warnRatio = 0.80;
        /** reject | degrade */
        private String exceedAction = "reject";
        private double hardLimitRatio = 1.50;
        /** 默认估算单价（元 / 百万 Token），供 /api/v1/budget/me 估算成本。 */
        private double inputPricePerMillionCny = 2.0;
        private double outputPricePerMillionCny = 8.0;

        public long getDailyTokenLimit() {
            return dailyTokenLimit;
        }

        public void setDailyTokenLimit(long dailyTokenLimit) {
            this.dailyTokenLimit = dailyTokenLimit;
        }

        public double getWarnRatio() {
            return warnRatio;
        }

        public void setWarnRatio(double warnRatio) {
            this.warnRatio = warnRatio;
        }

        public String getExceedAction() {
            return exceedAction;
        }

        public void setExceedAction(String exceedAction) {
            this.exceedAction = exceedAction;
        }

        public double getHardLimitRatio() {
            return hardLimitRatio;
        }

        public void setHardLimitRatio(double hardLimitRatio) {
            this.hardLimitRatio = hardLimitRatio;
        }

        public double getInputPricePerMillionCny() {
            return inputPricePerMillionCny;
        }

        public void setInputPricePerMillionCny(double inputPricePerMillionCny) {
            this.inputPricePerMillionCny = inputPricePerMillionCny;
        }

        public double getOutputPricePerMillionCny() {
            return outputPricePerMillionCny;
        }

        public void setOutputPricePerMillionCny(double outputPricePerMillionCny) {
            this.outputPricePerMillionCny = outputPricePerMillionCny;
        }
    }

    public static class Guardrail {
        private boolean enabled = true;
        /** observe | block */
        private String injectionMode = "observe";
        private boolean piiRedactionEnabled = true;
        private boolean citationCheckEnabled = true;

        public boolean isEnabled() {
            return enabled;
        }

        public void setEnabled(boolean enabled) {
            this.enabled = enabled;
        }

        public String getInjectionMode() {
            return injectionMode;
        }

        public void setInjectionMode(String injectionMode) {
            this.injectionMode = injectionMode;
        }

        public boolean isPiiRedactionEnabled() {
            return piiRedactionEnabled;
        }

        public void setPiiRedactionEnabled(boolean piiRedactionEnabled) {
            this.piiRedactionEnabled = piiRedactionEnabled;
        }

        public boolean isCitationCheckEnabled() {
            return citationCheckEnabled;
        }

        public void setCitationCheckEnabled(boolean citationCheckEnabled) {
            this.citationCheckEnabled = citationCheckEnabled;
        }
    }

    public static class Jwt {
        private String secret = DEFAULT_DEV_JWT_SECRET;
        private long expireMinutes = 1440;

        public String getSecret() {
            return secret;
        }

        public void setSecret(String secret) {
            this.secret = secret;
        }

        public long getExpireMinutes() {
            return expireMinutes;
        }

        public void setExpireMinutes(long expireMinutes) {
            this.expireMinutes = expireMinutes;
        }
    }

    public static class Ai {
        private String baseUrl = "http://127.0.0.1:8000";
        private String internalToken = "";
        private int connectTimeoutSeconds = 10;
        private int readTimeoutSeconds = 120;
        private int streamTimeoutSeconds = 180;

        public String getBaseUrl() {
            return baseUrl;
        }

        public void setBaseUrl(String baseUrl) {
            this.baseUrl = baseUrl;
        }

        public String getInternalToken() {
            return internalToken;
        }

        public void setInternalToken(String internalToken) {
            this.internalToken = internalToken;
        }

        public int getConnectTimeoutSeconds() {
            return connectTimeoutSeconds;
        }

        public void setConnectTimeoutSeconds(int connectTimeoutSeconds) {
            this.connectTimeoutSeconds = connectTimeoutSeconds;
        }

        public int getReadTimeoutSeconds() {
            return readTimeoutSeconds;
        }

        public void setReadTimeoutSeconds(int readTimeoutSeconds) {
            this.readTimeoutSeconds = readTimeoutSeconds;
        }

        public int getStreamTimeoutSeconds() {
            return streamTimeoutSeconds;
        }

        public void setStreamTimeoutSeconds(int streamTimeoutSeconds) {
            this.streamTimeoutSeconds = streamTimeoutSeconds;
        }
    }

    public static class Storage {
        private String backend = "local";
        private String localRoot = "../uploads";
        private S3 s3 = new S3();

        public String getBackend() {
            return backend;
        }

        public void setBackend(String backend) {
            this.backend = backend;
        }

        public String getLocalRoot() {
            return localRoot;
        }

        public void setLocalRoot(String localRoot) {
            this.localRoot = localRoot;
        }

        public S3 getS3() {
            return s3;
        }

        public void setS3(S3 s3) {
            this.s3 = s3;
        }

        public static class S3 {
            private String endpoint = "http://localhost:9000";
            private String accessKey = "rag";
            private String secretKey = "ragsecret";
            private String bucket = "rag-documents";

            public String getEndpoint() {
                return endpoint;
            }

            public void setEndpoint(String endpoint) {
                this.endpoint = endpoint;
            }

            public String getAccessKey() {
                return accessKey;
            }

            public void setAccessKey(String accessKey) {
                this.accessKey = accessKey;
            }

            public String getSecretKey() {
                return secretKey;
            }

            public void setSecretKey(String secretKey) {
                this.secretKey = secretKey;
            }

            public String getBucket() {
                return bucket;
            }

            public void setBucket(String bucket) {
                this.bucket = bucket;
            }
        }
    }
}
