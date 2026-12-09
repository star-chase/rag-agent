package com.ragagent.service;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;
import com.ragagent.client.PythonAiClient;
import com.ragagent.config.RagProperties;
import com.ragagent.dto.InternalAiDtos.ContextualizeResponse;
import com.ragagent.dto.InternalAiDtos.HistoryTurn;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.TreeMap;
import java.util.regex.Pattern;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.data.redis.core.Cursor;
import org.springframework.data.redis.core.RedisCallback;
import org.springframework.data.redis.core.ScanOptions;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.stereotype.Service;

/**
 * 热点问答缓存与多轮上下文隔离键生成服务：
 * - 单轮/自包含问题：qa:{kbId}:{md5}
 * - 多轮依赖上文追问（指代消解成功）：qa:{kbId}:ctx:{md5}
 * - 多轮依赖上文追问（退化历史指纹）：qa:{kbId}:hist:{fp}:{md5}
 * 所有键保留 qa:{kbId}: 前缀，文档/知识库变更时支持 SCAN 分批清理。
 */
@Service
public class QaCacheService {

    private static final Logger log = LoggerFactory.getLogger(QaCacheService.class);

    // 与 Python app/services/query_rewrite_service.py 的追问判定规则保持同步：
    // 故意保留在 Java 侧本地执行，使 80%+ 单轮独立问题直接命中 Redis 热点缓存，零 HTTP RPC 调 Python。
    private static final Pattern FOLLOWUP_PRONOUN_RE = Pattern.compile(
            "(它们|他们|她们|这个|这些|这种|这项|这里|那个|那些|那种|那项|那里|前者|后者|两者|以上|上述|上面|前面|刚才|刚刚|同样|顺便|接着|继续|它|他|她|该|此)"
    );
    private static final Pattern FOLLOWUP_PREFIX_RE = Pattern.compile(
            "^(那|那么|那如果|可是|但是|不过|如果|要是|另外|还有|而且|并且|再问|追问|同理|顺便)"
    );
    private static final Pattern FOLLOWUP_SUFFIX_RE = Pattern.compile("呢[？?]?$");
    private static final Pattern FOLLOWUP_BARE_ELLIPSIS_RE = Pattern.compile(
            "^(具体|一般|通常|大概|大概是|具体是)?(怎么申请|怎么算|怎么办|怎么处理|怎么报销|怎么走|多久|多久到账|多少天|多少钱|是多少|标准是多少|流程是什么|有什么要求|需要什么|需要什么证明|可以吗|行不行|能吗|有吗|包括什么|包含什么|条件是什么)[？?]?$"
    );
    private static final Pattern FOLLOWUP_EN_RE = Pattern.compile(
            "(?:\\b(?:it|its|they|them|their|this|that|these|those|he|she|former|latter|above|previous)\\b|^(?:and|but|what about|how about|also|then)\\b)",
            Pattern.CASE_INSENSITIVE
    );

    private final StringRedisTemplate redisTemplate;
    private final PythonAiClient pythonAiClient;
    private final ObjectMapper objectMapper;
    private final ObjectMapper canonicalMapper;
    private final Duration cacheTtl;

    public QaCacheService(
            StringRedisTemplate redisTemplate,
            PythonAiClient pythonAiClient,
            ObjectMapper objectMapper,
            RagProperties properties
    ) {
        this.redisTemplate = redisTemplate;
        this.pythonAiClient = pythonAiClient;
        this.objectMapper = objectMapper;
        this.canonicalMapper = objectMapper.copy()
                .configure(SerializationFeature.ORDER_MAP_ENTRIES_BY_KEYS, true)
                .configure(SerializationFeature.INDENT_OUTPUT, false);
        this.cacheTtl = Duration.ofSeconds(properties.getCacheTtlSeconds());
    }

    public record ResolvedQuery(String retrievalQuery, String cacheKey) {
    }

    public record CachedAnswer(String answer, List<Map<String, Object>> sources) {
    }

    public record CacheLookupResult(
            Optional<CachedAnswer> cachedAnswer,
            String retrievalQuery,
            List<String> cacheKeysToWrite
    ) {
    }

    public boolean isContextDependentFollowup(String question) {
        if (question == null) {
            return false;
        }
        String cleaned = question.trim();
        if (cleaned.isEmpty()) {
            return false;
        }
        return FOLLOWUP_PRONOUN_RE.matcher(cleaned).find()
                || FOLLOWUP_PREFIX_RE.matcher(cleaned).find()
                || FOLLOWUP_SUFFIX_RE.matcher(cleaned).find()
                || FOLLOWUP_BARE_ELLIPSIS_RE.matcher(cleaned).matches()
                || FOLLOWUP_EN_RE.matcher(cleaned).find();
    }

    public ResolvedQuery resolveQueryAndCacheKey(Long kbId, String question, List<HistoryTurn> history) {
        if (history == null || history.isEmpty() || !isContextDependentFollowup(question)) {
            return new ResolvedQuery(question, singleTurnKey(kbId, question));
        }

        ContextualizeResponse ctx = pythonAiClient.contextualize(question, history);
        if (ctx != null && ctx.standaloneQuery() != null && !ctx.standaloneQuery().isBlank()) {
            String standalone = ctx.standaloneQuery().trim();
            return new ResolvedQuery(standalone, contextualizedKey(kbId, standalone));
        }

        return new ResolvedQuery(question, historyFallbackKey(kbId, question, history));
    }

    /**
     * 先查缓存再按需调用 contextualize：
     * - 单轮/自包含问题：直接查 singleTurnKey，零 RPC；
     * - 多轮依赖上文追问：先用纯本地计算的 historyFallbackKey 查缓存，命中即跳过 Python contextualize（省去一次 RPC 与 LLM 调用）；
     * - 本地未命中时才做指代消解并查 contextualizedKey，命中则顺带回填 historyFallbackKey，未命中则返回双键供写入后统一失效。
     */
    public CacheLookupResult lookupOrResolve(Long kbId, String question, List<HistoryTurn> history) {
        if (history == null || history.isEmpty() || !isContextDependentFollowup(question)) {
            String key = singleTurnKey(kbId, question);
            return new CacheLookupResult(get(key), question, List.of(key));
        }

        String histKey = historyFallbackKey(kbId, question, history);
        Optional<CachedAnswer> histHit = get(histKey);
        if (histHit.isPresent()) {
            return new CacheLookupResult(histHit, question, List.of(histKey));
        }

        ContextualizeResponse ctx = pythonAiClient.contextualize(question, history);
        if (ctx != null && ctx.standaloneQuery() != null && !ctx.standaloneQuery().isBlank()) {
            String standalone = ctx.standaloneQuery().trim();
            String ctxKey = contextualizedKey(kbId, standalone);
            Optional<CachedAnswer> ctxHit = get(ctxKey);
            if (ctxHit.isPresent()) {
                CachedAnswer hit = ctxHit.get();
                set(histKey, hit.answer(), hit.sources());
                return new CacheLookupResult(ctxHit, standalone, List.of(ctxKey, histKey));
            }
            return new CacheLookupResult(Optional.empty(), standalone, List.of(ctxKey, histKey));
        }

        return new CacheLookupResult(Optional.empty(), question, List.of(histKey));
    }

    public Optional<CachedAnswer> get(String cacheKey) {
        try {
            String raw = redisTemplate.opsForValue().get(cacheKey);
            if (raw == null || raw.isBlank()) {
                return Optional.empty();
            }
            CachedAnswer parsed = objectMapper.readValue(raw, CachedAnswer.class);
            if (parsed == null || parsed.answer() == null) {
                return Optional.empty();
            }
            List<Map<String, Object>> safeSources = parsed.sources() != null ? parsed.sources() : List.of();
            return Optional.of(new CachedAnswer(parsed.answer(), safeSources));
        } catch (Exception ex) {
            log.debug("QA cache read degraded for key {}: {}", cacheKey, ex.getMessage());
            return Optional.empty();
        }
    }

    public void set(String cacheKey, String answer, List<Map<String, Object>> sources) {
        try {
            CachedAnswer payload = new CachedAnswer(answer, sources != null ? sources : List.of());
            redisTemplate.opsForValue().set(cacheKey, objectMapper.writeValueAsString(payload), cacheTtl);
        } catch (Exception ex) {
            log.debug("QA cache write skipped for key {}: {}", cacheKey, ex.getMessage());
        }
    }

    public void setAll(List<String> cacheKeys, String answer, List<Map<String, Object>> sources) {
        if (cacheKeys == null) {
            return;
        }
        for (String key : cacheKeys) {
            if (key != null && !key.isBlank()) {
                set(key, answer, sources);
            }
        }
    }

    public void invalidateKbCache(Long kbId) {
        String pattern = "qa:" + kbId + ":*";
        try {
            redisTemplate.execute((RedisCallback<Void>) connection -> {
                ScanOptions options = ScanOptions.scanOptions().match(pattern).count(100).build();
                List<byte[]> batch = new ArrayList<>(100);
                try (Cursor<byte[]> cursor = connection.keyCommands().scan(options)) {
                    while (cursor.hasNext()) {
                        batch.add(cursor.next());
                        if (batch.size() >= 100) {
                            connection.keyCommands().del(batch.toArray(new byte[0][]));
                            batch.clear();
                        }
                    }
                    if (!batch.isEmpty()) {
                        connection.keyCommands().del(batch.toArray(new byte[0][]));
                    }
                } catch (Exception ex) {
                    log.warn("Invalidate QA cache scan error for kb {}: {}", kbId, ex.getMessage());
                }
                return null;
            });
        } catch (Exception ex) {
            log.warn("Invalidate QA cache failed for kb {}: {}", kbId, ex.getMessage());
        }
    }

    public String singleTurnKey(Long kbId, String question) {
        return "qa:" + kbId + ":" + md5Hex(question.trim().toLowerCase(Locale.ROOT));
    }

    public String contextualizedKey(Long kbId, String standaloneQuery) {
        return "qa:" + kbId + ":ctx:" + md5Hex(standaloneQuery.trim().toLowerCase(Locale.ROOT));
    }

    public String historyFallbackKey(Long kbId, String question, List<HistoryTurn> history) {
        String fp = historyFingerprint(history);
        return "qa:" + kbId + ":hist:" + fp + ":" + md5Hex(question.trim().toLowerCase(Locale.ROOT));
    }

    public String historyFingerprint(List<HistoryTurn> history) {
        int start = Math.max(0, history.size() - 4);
        List<Map<String, String>> tail = new ArrayList<>();
        for (int i = start; i < history.size(); i++) {
            HistoryTurn turn = history.get(i);
            Map<String, String> item = new TreeMap<>();
            item.put("content", turn.content() == null ? "" : turn.content().trim());
            item.put("role", turn.role() == null ? "" : turn.role());
            tail.add(item);
        }
        try {
            String raw = canonicalMapper.writeValueAsString(tail);
            return md5Hex(raw).substring(0, 12);
        } catch (JsonProcessingException ex) {
            throw new IllegalStateException("Failed to serialize canonical history fingerprint", ex);
        }
    }

    private static String md5Hex(String input) {
        try {
            MessageDigest md = MessageDigest.getInstance("MD5");
            byte[] digest = md.digest(input.getBytes(StandardCharsets.UTF_8));
            StringBuilder sb = new StringBuilder(digest.length * 2);
            for (byte b : digest) {
                sb.append(String.format("%02x", b));
            }
            return sb.toString();
        } catch (NoSuchAlgorithmException ex) {
            throw new IllegalStateException("MD5 algorithm unavailable", ex);
        }
    }
}
