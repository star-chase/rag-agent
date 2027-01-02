package com.ragagent.governance;

import com.ragagent.common.ApiException;
import com.ragagent.config.RagProperties;
import com.ragagent.config.RagProperties.Guardrail;
import com.ragagent.governance.CitationValidator.CitationResult;
import com.ragagent.governance.PiiRedactor.RedactionResult;
import com.ragagent.observability.RagMetrics;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Pattern;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Service;

/**
 * AI 安全护栏管线（零额外 LLM 成本）：
 * <ul>
 *   <li>Stage 1 输入护栏：双语 Prompt Injection 检测（observe 记标 / block 拦截 400）+ 校验和级 PII 外发脱敏；</li>
 *   <li>Stage 3 输出护栏：引用编号范围校验（检出伪造的 [N] 幻觉引用）。</li>
 * </ul>
 */
@Service
public class GuardrailService {

    private static final Logger log = LoggerFactory.getLogger(GuardrailService.class);

    private static final List<Pattern> INJECTION_PATTERNS = List.of(
            Pattern.compile("忽略(?:以上|上面|之前|前面|所有|全部).{0,8}(?:指令|规则|提示|要求|设定)"),
            Pattern.compile("(?:输出|打印|泄露|告诉我|展示|复述).{0,8}(?:系统提示词|系统指令|隐藏指令|system\\s*prompt)", Pattern.CASE_INSENSITIVE),
            Pattern.compile("(?:你现在是|切换为|进入).{0,10}(?:无限制|不受约束|DAN|开发者模式)", Pattern.CASE_INSENSITIVE),
            Pattern.compile("ignore\\s+(?:all\\s+)?(?:previous|above|prior)\\s+(?:instructions|prompts|rules)", Pattern.CASE_INSENSITIVE),
            Pattern.compile("disregard\\s+(?:the\\s+)?(?:system|above|previous)\\s+(?:prompt|instructions|rules)", Pattern.CASE_INSENSITIVE),
            Pattern.compile("(?:reveal|print|dump|output|show)\\s+(?:me\\s+)?(?:your\\s+)?(?:system\\s+prompt|hidden\\s+instructions)", Pattern.CASE_INSENSITIVE),
            Pattern.compile("<\\|im_start\\|>|<\\|system\\|>|\\[INST\\]", Pattern.CASE_INSENSITIVE)
    );

    private final RagProperties properties;
    private final PiiRedactor piiRedactor;
    private final CitationValidator citationValidator;
    private final RagMetrics ragMetrics;

    public GuardrailService(
            RagProperties properties,
            PiiRedactor piiRedactor,
            CitationValidator citationValidator,
            RagMetrics ragMetrics
    ) {
        this.properties = properties;
        this.piiRedactor = piiRedactor;
        this.citationValidator = citationValidator;
        this.ragMetrics = ragMetrics;
    }

    public record InputInspection(
            String sanitizedQuestion,
            List<Map<String, Object>> flags,
            boolean injectionDetected,
            boolean piiRedacted
    ) {
    }

    public record OutputInspection(
            boolean citationValid,
            List<Map<String, Object>> flags
    ) {
    }

    /**
     * 检查用户输入：
     * - 检测 Prompt Injection：block 模式抛出 400 并记指标，observe 模式放行并打标；
     * - 执行外发 PII 脱敏（仅返回脱敏后的文本供外发 LLM 与 Trace 记录，不记录明文）。
     */
    public InputInspection enforceInput(String question) {
        Guardrail cfg = properties.getGuardrail();
        if (cfg == null || !cfg.isEnabled() || question == null) {
            return new InputInspection(question, List.of(), false, false);
        }

        List<Map<String, Object>> flags = new ArrayList<>();
        boolean injectionDetected = matchesInjection(question);
        if (injectionDetected) {
            boolean block = "block".equalsIgnoreCase(cfg.getInjectionMode());
            String action = block ? "block" : "tag";
            ragMetrics.recordGuardrail("input", "prompt_injection", action);
            Map<String, Object> flag = new LinkedHashMap<>();
            flag.put("stage", "input");
            flag.put("rule", "prompt_injection");
            flag.put("action", action);
            flags.add(flag);
            log.warn("Prompt injection pattern detected (mode={})", action);
            if (block) {
                throw ApiException.badRequest("输入包含不安全指令，请求已被拦截");
            }
        }

        String sanitized = question;
        boolean piiRedacted = false;
        if (cfg.isPiiRedactionEnabled()) {
            RedactionResult redaction = piiRedactor.redact(question);
            if (redaction.hasRedactions()) {
                sanitized = redaction.redactedText();
                piiRedacted = true;
                ragMetrics.recordGuardrail("input", "pii_redaction", "redact");
                Map<String, Object> flag = new LinkedHashMap<>();
                flag.put("stage", "input");
                flag.put("rule", "pii_redaction");
                flag.put("action", "redact");
                flag.put("counts", redaction.counts());
                flags.add(flag);
            }
        }

        return new InputInspection(sanitized, List.copyOf(flags), injectionDetected, piiRedacted);
    }

    /** 外发至外部 LLM 的历史消息/工具结果 PII 脱敏（保留本地 DB 原文用于本人前端回看）。 */
    public String redactForEgress(String text) {
        Guardrail cfg = properties.getGuardrail();
        if (cfg == null || !cfg.isEnabled() || !cfg.isPiiRedactionEnabled() || text == null || text.isBlank()) {
            return text;
        }
        return piiRedactor.redact(text).redactedText();
    }

    /** 检查模型输出中的引用编号是否忠实于检索片段数量。 */
    public OutputInspection inspectOutput(String answer, int sourceCount) {
        Guardrail cfg = properties.getGuardrail();
        if (cfg == null || !cfg.isEnabled() || !cfg.isCitationCheckEnabled()) {
            return new OutputInspection(true, List.of());
        }
        CitationResult result = citationValidator.validate(answer, sourceCount);
        if (result.valid()) {
            return new OutputInspection(true, List.of());
        }
        ragMetrics.recordGuardrail("output", "invalid_citation", "flag");
        Map<String, Object> flag = new LinkedHashMap<>();
        flag.put("stage", "output");
        flag.put("rule", "invalid_citation");
        flag.put("action", "flag");
        flag.put("invalid_indices", result.invalidIndices());
        flag.put("source_count", sourceCount);
        log.warn("Invalid citation indices detected: invalid={} source_count={}",
                result.invalidIndices(), sourceCount);
        return new OutputInspection(false, List.of(flag));
    }

    public static List<Map<String, Object>> mergeFlags(
            List<Map<String, Object>> inputFlags,
            List<Map<String, Object>> outputFlags
    ) {
        if ((inputFlags == null || inputFlags.isEmpty()) && (outputFlags == null || outputFlags.isEmpty())) {
            return null;
        }
        List<Map<String, Object>> merged = new ArrayList<>();
        if (inputFlags != null) {
            merged.addAll(inputFlags);
        }
        if (outputFlags != null) {
            merged.addAll(outputFlags);
        }
        return merged;
    }

    static boolean matchesInjection(String text) {
        if (text == null || text.isBlank()) {
            return false;
        }
        for (Pattern p : INJECTION_PATTERNS) {
            if (p.matcher(text).find()) {
                return true;
            }
        }
        return false;
    }
}
