package com.ragagent.agent.llm;

/**
 * 单次 LLM 调用的路由选项（模型档位）。
 */
public record LlmCallOptions(ModelTier tier) {

    public enum ModelTier {
        PRIMARY("primary"),
        FAST("fast");

        private final String wireValue;

        ModelTier(String wireValue) {
            this.wireValue = wireValue;
        }

        public String wireValue() {
            return wireValue;
        }
    }

    public LlmCallOptions {
        tier = tier == null ? ModelTier.PRIMARY : tier;
    }

    public static LlmCallOptions primary() {
        return new LlmCallOptions(ModelTier.PRIMARY);
    }

    public static LlmCallOptions fast() {
        return new LlmCallOptions(ModelTier.FAST);
    }
}
