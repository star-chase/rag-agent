package com.ragagent.agent.llm;

/** 模型返回的 token 用量；供应商没返回的字段保持 null，不做估算。 */
public record LlmUsage(Integer promptTokens, Integer completionTokens, Integer totalTokens) {

    public static final LlmUsage EMPTY = new LlmUsage(null, null, null);

    public LlmUsage plus(LlmUsage other) {
        if (other == null) {
            return this;
        }
        return new LlmUsage(add(promptTokens, other.promptTokens), add(completionTokens, other.completionTokens),
                add(totalTokens, other.totalTokens));
    }

    private static Integer add(Integer a, Integer b) {
        if (a == null) {
            return b;
        }
        if (b == null) {
            return a;
        }
        return a + b;
    }
}
