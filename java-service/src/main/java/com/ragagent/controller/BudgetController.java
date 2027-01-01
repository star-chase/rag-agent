package com.ragagent.controller;

import com.ragagent.dto.ObservabilityDtos.BudgetSummaryOut;
import com.ragagent.entity.UserEntity;
import com.ragagent.governance.TokenBudgetService;
import com.ragagent.security.CurrentUser;
import com.ragagent.service.RateLimitService;
import io.swagger.v3.oas.annotations.Operation;
import io.swagger.v3.oas.annotations.tags.Tag;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("${rag.api-v1-prefix:/api/v1}/budget")
@Tag(name = "budget", description = "RAG + Agent 统一每日 Token 预算与成本查询")
public class BudgetController {

    private final TokenBudgetService tokenBudgetService;
    private final RateLimitService rateLimitService;

    public BudgetController(TokenBudgetService tokenBudgetService, RateLimitService rateLimitService) {
        this.tokenBudgetService = tokenBudgetService;
        this.rateLimitService = rateLimitService;
    }

    @GetMapping("/me")
    @Operation(summary = "查询当前用户当日 Token 用量（RAG + Agent）、预算档位状态与预估成本")
    public BudgetSummaryOut myBudget(@CurrentUser UserEntity user) {
        rateLimitService.checkReadRateLimit(user.getId());
        return tokenBudgetService.getSummary(user.getId());
    }
}
