package com.ragagent.controller;

import com.ragagent.dto.AuthDtos.TokenResponse;
import com.ragagent.dto.AuthDtos.UserLoginRequest;
import com.ragagent.dto.AuthDtos.UserOut;
import com.ragagent.dto.AuthDtos.UserRegisterRequest;
import com.ragagent.service.AuthService;
import io.swagger.v3.oas.annotations.Operation;
import io.swagger.v3.oas.annotations.tags.Tag;
import jakarta.validation.Valid;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.ResponseStatus;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("${rag.api-v1-prefix:/api/v1}/auth")
@Tag(name = "auth", description = "认证路由：注册 / 登录")
public class AuthController {

    private final AuthService authService;

    public AuthController(AuthService authService) {
        this.authService = authService;
    }

    @PostMapping("/register")
    @ResponseStatus(HttpStatus.CREATED)
    @Operation(summary = "用户注册")
    public UserOut register(@Valid @RequestBody UserRegisterRequest request) {
        return authService.register(request);
    }

    @PostMapping(value = "/login", consumes = MediaType.APPLICATION_FORM_URLENCODED_VALUE)
    @Operation(summary = "OAuth2 密码模式登录（兼容前端表单与 Swagger）")
    public TokenResponse loginForm(
            @RequestParam("username") String username,
            @RequestParam("password") String password
    ) {
        return authService.login(username, password);
    }

    @PostMapping(value = "/login", consumes = MediaType.APPLICATION_JSON_VALUE)
    @Operation(summary = "JSON 登录")
    public TokenResponse loginJson(@Valid @RequestBody UserLoginRequest request) {
        return authService.login(request.email(), request.password());
    }
}
