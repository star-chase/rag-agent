package com.ragagent.governance;

import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import org.springframework.stereotype.Component;

/**
 * 输出引用忠实度护栏：剥离 Markdown 代码块后解析回答中的 [N] / [1, 2] 引用编号，
 * 校验每个编号是否落在检索片段范围 [1, sourceCount] 内，检出模型伪造的越界引用。
 */
@Component
public class CitationValidator {

    private static final Pattern FENCED_CODE_RE = Pattern.compile("```[\\s\\S]*?```");
    private static final Pattern INLINE_CODE_RE = Pattern.compile("`[^`]*`");
    private static final Pattern CITATION_RE = Pattern.compile("\\[(\\d+(?:\\s*,\\s*\\d+)*)\\]");

    public record CitationResult(boolean valid, List<Integer> citedIndices, List<Integer> invalidIndices) {
    }

    public CitationResult validate(String answer, int sourceCount) {
        if (answer == null || answer.isBlank()) {
            return new CitationResult(true, List.of(), List.of());
        }
        String stripped = FENCED_CODE_RE.matcher(answer).replaceAll(" ");
        stripped = INLINE_CODE_RE.matcher(stripped).replaceAll(" ");

        Set<Integer> cited = new LinkedHashSet<>();
        Set<Integer> invalid = new LinkedHashSet<>();
        Matcher matcher = CITATION_RE.matcher(stripped);
        while (matcher.find()) {
            String inner = matcher.group(1);
            for (String token : inner.split(",")) {
                String trimmed = token.trim();
                if (trimmed.isEmpty()) {
                    continue;
                }
                try {
                    int idx = Integer.parseInt(trimmed);
                    cited.add(idx);
                    if (idx < 1 || idx > sourceCount) {
                        invalid.add(idx);
                    }
                } catch (NumberFormatException ignored) {
                    // ignore overflow
                }
            }
        }
        return new CitationResult(invalid.isEmpty(), new ArrayList<>(cited), new ArrayList<>(invalid));
    }
}
