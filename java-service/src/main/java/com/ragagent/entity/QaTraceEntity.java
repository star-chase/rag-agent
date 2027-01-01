package com.ragagent.entity;

import com.baomidou.mybatisplus.annotation.FieldFill;
import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableField;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import java.time.OffsetDateTime;
import java.util.List;
import java.util.Map;

/** 全链路问答 Trace 实体（统一覆盖 RAG 与 Agent 路径）。 */
@TableName(value = "qa_traces", autoResultMap = true)
public class QaTraceEntity {

    public static final String PATH_RAG = "rag";
    public static final String PATH_AGENT = "agent";

    @TableId(type = IdType.AUTO)
    private Long id;
    private String requestId;
    private Long userId;
    private Long conversationId;
    private Long messageId;
    private Long knowledgeBaseId;
    private Long agentRunId;
    private String path;
    private String question;
    private String rewrittenQuery;

    @TableField(typeHandler = JsonbListTypeHandler.class)
    private List<Map<String, Object>> retrievedChunks;

    private String answerPreview;
    private String model;
    private String modelTarget;
    private Boolean fallbackUsed;
    private Boolean cached;
    private Boolean refused;
    private Boolean rerankFallback;
    private Integer promptTokens;
    private Integer completionTokens;
    private Integer totalTokens;
    private Integer retrievalMs;
    private Integer rerankMs;
    private Integer ttftMs;
    private Integer totalMs;

    @TableField(typeHandler = JsonbListTypeHandler.class)
    private List<Map<String, Object>> guardrailFlags;

    private Boolean citationValid;
    private String errorCode;

    @TableField(fill = FieldFill.INSERT)
    private OffsetDateTime createdAt;

    @TableField(fill = FieldFill.INSERT_UPDATE)
    private OffsetDateTime updatedAt;

    public Long getId() {
        return id;
    }

    public void setId(Long id) {
        this.id = id;
    }

    public String getRequestId() {
        return requestId;
    }

    public void setRequestId(String requestId) {
        this.requestId = requestId;
    }

    public Long getUserId() {
        return userId;
    }

    public void setUserId(Long userId) {
        this.userId = userId;
    }

    public Long getConversationId() {
        return conversationId;
    }

    public void setConversationId(Long conversationId) {
        this.conversationId = conversationId;
    }

    public Long getMessageId() {
        return messageId;
    }

    public void setMessageId(Long messageId) {
        this.messageId = messageId;
    }

    public Long getKnowledgeBaseId() {
        return knowledgeBaseId;
    }

    public void setKnowledgeBaseId(Long knowledgeBaseId) {
        this.knowledgeBaseId = knowledgeBaseId;
    }

    public Long getAgentRunId() {
        return agentRunId;
    }

    public void setAgentRunId(Long agentRunId) {
        this.agentRunId = agentRunId;
    }

    public String getPath() {
        return path;
    }

    public void setPath(String path) {
        this.path = path;
    }

    public String getQuestion() {
        return question;
    }

    public void setQuestion(String question) {
        this.question = question;
    }

    public String getRewrittenQuery() {
        return rewrittenQuery;
    }

    public void setRewrittenQuery(String rewrittenQuery) {
        this.rewrittenQuery = rewrittenQuery;
    }

    public List<Map<String, Object>> getRetrievedChunks() {
        return retrievedChunks;
    }

    public void setRetrievedChunks(List<Map<String, Object>> retrievedChunks) {
        this.retrievedChunks = retrievedChunks;
    }

    public String getAnswerPreview() {
        return answerPreview;
    }

    public void setAnswerPreview(String answerPreview) {
        this.answerPreview = answerPreview;
    }

    public String getModel() {
        return model;
    }

    public void setModel(String model) {
        this.model = model;
    }

    public String getModelTarget() {
        return modelTarget;
    }

    public void setModelTarget(String modelTarget) {
        this.modelTarget = modelTarget;
    }

    public Boolean getFallbackUsed() {
        return fallbackUsed;
    }

    public void setFallbackUsed(Boolean fallbackUsed) {
        this.fallbackUsed = fallbackUsed;
    }

    public Boolean getCached() {
        return cached;
    }

    public void setCached(Boolean cached) {
        this.cached = cached;
    }

    public Boolean getRefused() {
        return refused;
    }

    public void setRefused(Boolean refused) {
        this.refused = refused;
    }

    public Boolean getRerankFallback() {
        return rerankFallback;
    }

    public void setRerankFallback(Boolean rerankFallback) {
        this.rerankFallback = rerankFallback;
    }

    public Integer getPromptTokens() {
        return promptTokens;
    }

    public void setPromptTokens(Integer promptTokens) {
        this.promptTokens = promptTokens;
    }

    public Integer getCompletionTokens() {
        return completionTokens;
    }

    public void setCompletionTokens(Integer completionTokens) {
        this.completionTokens = completionTokens;
    }

    public Integer getTotalTokens() {
        return totalTokens;
    }

    public void setTotalTokens(Integer totalTokens) {
        this.totalTokens = totalTokens;
    }

    public Integer getRetrievalMs() {
        return retrievalMs;
    }

    public void setRetrievalMs(Integer retrievalMs) {
        this.retrievalMs = retrievalMs;
    }

    public Integer getRerankMs() {
        return rerankMs;
    }

    public void setRerankMs(Integer rerankMs) {
        this.rerankMs = rerankMs;
    }

    public Integer getTtftMs() {
        return ttftMs;
    }

    public void setTtftMs(Integer ttftMs) {
        this.ttftMs = ttftMs;
    }

    public Integer getTotalMs() {
        return totalMs;
    }

    public void setTotalMs(Integer totalMs) {
        this.totalMs = totalMs;
    }

    public List<Map<String, Object>> getGuardrailFlags() {
        return guardrailFlags;
    }

    public void setGuardrailFlags(List<Map<String, Object>> guardrailFlags) {
        this.guardrailFlags = guardrailFlags;
    }

    public Boolean getCitationValid() {
        return citationValid;
    }

    public void setCitationValid(Boolean citationValid) {
        this.citationValid = citationValid;
    }

    public String getErrorCode() {
        return errorCode;
    }

    public void setErrorCode(String errorCode) {
        this.errorCode = errorCode;
    }

    public OffsetDateTime getCreatedAt() {
        return createdAt;
    }

    public void setCreatedAt(OffsetDateTime createdAt) {
        this.createdAt = createdAt;
    }

    public OffsetDateTime getUpdatedAt() {
        return updatedAt;
    }

    public void setUpdatedAt(OffsetDateTime updatedAt) {
        this.updatedAt = updatedAt;
    }
}
