package com.ragagent.controller;

import com.ragagent.dto.ObservabilityDtos.FeedbackOut;
import com.ragagent.dto.ObservabilityDtos.FeedbackRequest;
import com.ragagent.dto.ObservabilityDtos.QaTraceOut;
import com.ragagent.entity.UserEntity;
import com.ragagent.observability.FeedbackService;
import com.ragagent.observability.QaTraceService;
import com.ragagent.security.CurrentUser;
import com.ragagent.service.RateLimitService;
import io.swagger.v3.oas.annotations.Operation;
import io.swagger.v3.oas.annotations.tags.Tag;
import jakarta.validation.Valid;
import java.util.List;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("${rag.api-v1-prefix:/api/v1}")
@Tag(name = "observability", description = "全链路问答 Trace 查询与消息反馈闭环")
public class ObservabilityController {

    private final FeedbackService feedbackService;
    private final QaTraceService qaTraceService;
    private final RateLimitService rateLimitService;

    public ObservabilityController(
            FeedbackService feedbackService,
            QaTraceService qaTraceService,
            RateLimitService rateLimitService
    ) {
        this.feedbackService = feedbackService;
        this.qaTraceService = qaTraceService;
        this.rateLimitService = rateLimitService;
    }

    @PostMapping("/messages/{messageId}/feedback")
    @Operation(summary = "提交或更新助手回答的点赞/点踩反馈")
    public FeedbackOut submitFeedback(
            @PathVariable Long messageId,
            @Valid @RequestBody FeedbackRequest request,
            @CurrentUser UserEntity user
    ) {
        rateLimitService.checkActionRateLimit(user.getId());
        return feedbackService.submitFeedback(user.getId(), messageId, request);
    }

    @GetMapping("/traces/{requestId}")
    @Operation(summary = "按 X-Request-Id 查询单次问答全链路 Trace（仅本人数据）")
    public QaTraceOut getTrace(
            @PathVariable String requestId,
            @CurrentUser UserEntity user
    ) {
        rateLimitService.checkReadRateLimit(user.getId());
        return qaTraceService.getByRequestId(user.getId(), requestId);
    }

    @GetMapping("/traces")
    @Operation(summary = "按反馈/拒答/引用越界/主备切换条件筛选当前用户的问答 Trace（Badcase 排查）")
    public List<QaTraceOut> listTraces(
            @RequestParam(required = false) String rating,
            @RequestParam(required = false) Boolean refused,
            @RequestParam(name = "citation_valid", required = false) Boolean citationValid,
            @RequestParam(name = "fallback_used", required = false) Boolean fallbackUsed,
            @RequestParam(defaultValue = "50") int limit,
            @CurrentUser UserEntity user
    ) {
        rateLimitService.checkReadRateLimit(user.getId());
        return qaTraceService.listTraces(user.getId(), rating, refused, citationValid, fallbackUsed, limit);
    }
}
