package com.ragagent.controller;

import com.ragagent.service.HealthService;
import io.swagger.v3.oas.annotations.Operation;
import io.swagger.v3.oas.annotations.tags.Tag;
import java.util.Map;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("${rag.api-v1-prefix:/api/v1}")
@Tag(name = "health", description = "健康检查路由")
public class HealthController {

    private final HealthService healthService;

    public HealthController(HealthService healthService) {
        this.healthService = healthService;
    }

    @GetMapping("/health")
    @Operation(summary = "聚合探活：检查 PostgreSQL / Redis / Python AI 服务状态")
    public Map<String, Object> health() {
        return healthService.check();
    }
}
