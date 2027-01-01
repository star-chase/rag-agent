package com.ragagent.governance;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.springframework.stereotype.Component;

/**
 * 确定性 PII 外发脱敏器（零额外 LLM 延迟，带校验和防误伤）：
 * <ul>
 *   <li>中国大陆手机号 -> [PHONE]</li>
 *   <li>18 位居民身份证号（含 ISO 7064 Mod 11-2 校验位验证，不误伤随机 18 位订单号）-> [ID_CARD]</li>
 *   <li>电子邮箱 -> [EMAIL]</li>
 *   <li>16-19 位银行卡号（含 Luhn 算法校验）-> [BANK_CARD]</li>
 *   <li>OpenAI/供应商 API Key 片段（sk-...）-> [SECRET_KEY]</li>
 * </ul>
 */
@Component
public class PiiRedactor {

    private static final Pattern SECRET_KEY_RE = Pattern.compile("sk-[A-Za-z0-9_\\-]{8,}");
    private static final Pattern EMAIL_RE = Pattern.compile("[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}");
    private static final Pattern ID_CARD_RE = Pattern.compile(
            "(?<!\\d)([1-9]\\d{5}(?:19|20)\\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\\d|3[01])\\d{3}[\\dXx])(?!\\d)"
    );
    private static final Pattern BANK_CARD_RE = Pattern.compile("(?<!\\d)([3-6]\\d{15,18})(?!\\d)");
    private static final Pattern PHONE_RE = Pattern.compile("(?<!\\d)(1[3-9]\\d{9})(?!\\d)");

    private static final int[] ID_WEIGHTS = {7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2};
    private static final char[] ID_CHECKS = {'1', '0', 'X', '9', '8', '7', '6', '5', '4', '3', '2'};

    public record RedactionResult(String redactedText, Map<String, Integer> counts) {
        public boolean hasRedactions() {
            return counts != null && !counts.isEmpty();
        }
    }

    public RedactionResult redact(String input) {
        if (input == null || input.isEmpty()) {
            return new RedactionResult(input, Map.of());
        }
        Map<String, Integer> counts = new LinkedHashMap<>();
        String current = input;

        current = replacePattern(current, SECRET_KEY_RE, "[SECRET_KEY]", "secret_key", counts, null);
        current = replacePattern(current, EMAIL_RE, "[EMAIL]", "email", counts, null);
        current = replacePattern(current, ID_CARD_RE, "[ID_CARD]", "id_card", counts, PiiRedactor::isValidCnIdCard);
        current = replacePattern(current, BANK_CARD_RE, "[BANK_CARD]", "bank_card", counts, PiiRedactor::isValidLuhn);
        current = replacePattern(current, PHONE_RE, "[PHONE]", "phone", counts, null);

        return new RedactionResult(current, Map.copyOf(counts));
    }

    private interface MatchValidator {
        boolean test(String value);
    }

    private static String replacePattern(
            String text,
            Pattern pattern,
            String replacement,
            String key,
            Map<String, Integer> counts,
            MatchValidator validator
    ) {
        Matcher m = pattern.matcher(text);
        StringBuilder sb = new StringBuilder(text.length());
        int hits = 0;
        while (m.find()) {
            String candidate = m.groupCount() >= 1 ? m.group(1) : m.group();
            if (validator == null || validator.test(candidate)) {
                m.appendReplacement(sb, Matcher.quoteReplacement(replacement));
                hits++;
            } else {
                m.appendReplacement(sb, Matcher.quoteReplacement(m.group()));
            }
        }
        m.appendTail(sb);
        if (hits > 0) {
            counts.merge(key, hits, Integer::sum);
        }
        return sb.toString();
    }

    /** GB 11643-1999 / ISO 7064 Mod 11-2 中国 18 位身份证校验位验证。 */
    public static boolean isValidCnIdCard(String id) {
        if (id == null || id.length() != 18) {
            return false;
        }
        int sum = 0;
        for (int i = 0; i < 17; i++) {
            char c = id.charAt(i);
            if (c < '0' || c > '9') {
                return false;
            }
            sum += (c - '0') * ID_WEIGHTS[i];
        }
        char expected = ID_CHECKS[sum % 11];
        char actual = Character.toUpperCase(id.charAt(17));
        return expected == actual;
    }

    /** Luhn 算法校验 16-19 位银行卡号。 */
    public static boolean isValidLuhn(String digits) {
        if (digits == null || digits.length() < 16 || digits.length() > 19) {
            return false;
        }
        int sum = 0;
        boolean doubleDigit = false;
        for (int i = digits.length() - 1; i >= 0; i--) {
            char c = digits.charAt(i);
            if (c < '0' || c > '9') {
                return false;
            }
            int d = c - '0';
            if (doubleDigit) {
                d *= 2;
                if (d > 9) {
                    d -= 9;
                }
            }
            sum += d;
            doubleDigit = !doubleDigit;
        }
        return sum % 10 == 0;
    }
}
