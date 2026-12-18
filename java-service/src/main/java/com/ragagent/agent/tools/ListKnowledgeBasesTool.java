package com.ragagent.agent.tools;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ObjectNode;
import com.ragagent.agent.tool.AgentTool;
import com.ragagent.agent.tool.ToolArgs;
import com.ragagent.agent.tool.ToolContext;
import com.ragagent.dto.DocumentDtos.DocumentOut;
import com.ragagent.dto.KnowledgeBaseDtos.KnowledgeBaseWithStats;
import com.ragagent.entity.KnowledgeBaseEntity;
import com.ragagent.service.DocumentService;
import com.ragagent.service.KnowledgeBaseService;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.springframework.stereotype.Component;

/** 只读：列出当前用户自己的知识库与文档状态（直接调 Service 查库，owner 过滤在 SQL 层）。 */
@Component
public class ListKnowledgeBasesTool implements AgentTool {

    public static final String NAME = "list_my_knowledge_bases";
    private static final Set<String> ARGS = Set.of("knowledge_base_id", "status");
    private static final Set<String> STATUSES = Set.of("pending", "processing", "ready", "failed");
    private static final int MAX_KBS = 20;
    private static final int MAX_DOCS_PER_KB = 20;
    private static final int MAX_DOCS_SINGLE_KB = 50;

    private final KnowledgeBaseService knowledgeBaseService;
    private final DocumentService documentService;

    public ListKnowledgeBasesTool(KnowledgeBaseService knowledgeBaseService, DocumentService documentService) {
        this.knowledgeBaseService = knowledgeBaseService;
        this.documentService = documentService;
    }

    @Override
    public String name() {
        return NAME;
    }

    @Override
    public String description() {
        return "列出当前用户自己的知识库及其中文档的处理状态（pending/processing/ready/failed）和失败原因。"
                + "可按知识库 ID 或文档状态过滤。只读。";
    }

    @Override
    public ObjectNode parameters() {
        ObjectNode s = ToolArgs.schema();
        ToolArgs.prop(s, "knowledge_base_id", "integer", "只看某个知识库；不传则列出全部").put("minimum", 1);
        ObjectNode status = ToolArgs.prop(s, "status", "string", "只看某种状态的文档");
        status.putArray("enum").add("pending").add("processing").add("ready").add("failed");
        return s;
    }

    @Override
    public Object execute(ToolContext ctx, JsonNode args) {
        ToolArgs.rejectUnknown(args, ARGS);
        Long kbId = ToolArgs.longValue(args, "knowledge_base_id", false, 1, Long.MAX_VALUE);
        String status = ToolArgs.enumValue(args, "status", STATUSES);

        Map<String, Object> out = new LinkedHashMap<>();
        if (kbId != null) {
            KnowledgeBaseEntity kb = knowledgeBaseService.requireOwned(kbId, ctx.userId());
            long totalCount = documentService.countDocuments(kb.getId(), null);
            List<DocumentOut> docs = documentService
                    .listDocumentsByKbIds(List.of(kb.getId()), ctx.userId(), status, MAX_DOCS_SINGLE_KB + 1)
                    .getOrDefault(kb.getId(), List.of());
            boolean truncated = docs.size() > MAX_DOCS_SINGLE_KB;
            List<Map<String, Object>> view = docsView(docs, MAX_DOCS_SINGLE_KB);
            out.put("knowledge_base", Map.of("id", kb.getId(), "name", kb.getName()));
            // document_count 始终表示该知识库真实文档总数（与全库列表语义一致）；过滤/截断数另用 matched_count / returned_count 表示
            out.put("document_count", totalCount);
            if (status != null) {
                out.put("matched_count", documentService.countDocuments(kb.getId(), status));
            }
            out.put("returned_count", view.size());
            out.put("documents", view);
            if (truncated) {
                out.put("truncated", true);
            }
            return out;
        }
        List<KnowledgeBaseWithStats> kbs = knowledgeBaseService.listKnowledgeBases(ctx.userId());
        List<KnowledgeBaseWithStats> shown = kbs.stream().limit(MAX_KBS).toList();
        // 一次查询下推 owner/status/每库上限，避免 N+1 与大库全表入内存
        Map<Long, List<DocumentOut>> docsByKb = documentService.listDocumentsByKbIds(
                shown.stream().map(KnowledgeBaseWithStats::getId).toList(), ctx.userId(), status, MAX_DOCS_PER_KB + 1);
        List<Map<String, Object>> kbViews = new ArrayList<>();
        for (KnowledgeBaseWithStats kb : shown) {
            List<DocumentOut> kbDocs = docsByKb.getOrDefault(kb.getId(), List.of());
            boolean docsTruncated = kbDocs.size() > MAX_DOCS_PER_KB;
            List<Map<String, Object>> view = docsView(kbDocs, MAX_DOCS_PER_KB);
            Map<String, Object> v = new LinkedHashMap<>();
            v.put("id", kb.getId());
            v.put("name", kb.getName());
            v.put("is_current_conversation_kb", kb.getId().equals(ctx.knowledgeBaseId()));
            v.put("document_count", kb.getDocumentCount());
            v.put("ready_count", kb.getReadyCount());
            v.put("returned_count", view.size());
            v.put("documents", view);
            if (docsTruncated) {
                v.put("documents_truncated", true);
            }
            kbViews.add(v);
        }
        out.put("knowledge_base_count", kbs.size());
        out.put("knowledge_bases", kbViews);
        if (kbs.size() > MAX_KBS) {
            out.put("truncated", true);
        }
        return out;
    }

    private static List<Map<String, Object>> docsView(List<DocumentOut> docs, int limit) {
        List<Map<String, Object>> list = new ArrayList<>();
        for (DocumentOut d : docs) {
            if (list.size() >= limit) {
                break;
            }
            Map<String, Object> v = new LinkedHashMap<>();
            v.put("id", d.id());
            v.put("filename", d.filename());
            v.put("status", d.status());
            v.put("chunk_count", d.chunkCount());
            if (d.errorMessage() != null) {
                v.put("error_message", ToolArgs.truncate(d.errorMessage(), 200));
            }
            list.add(v);
        }
        return list;
    }
}
