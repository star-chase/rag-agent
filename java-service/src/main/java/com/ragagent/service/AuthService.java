package com.ragagent.service;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.ragagent.common.ApiException;
import com.ragagent.dto.AuthDtos.TokenResponse;
import com.ragagent.dto.AuthDtos.UserOut;
import com.ragagent.dto.AuthDtos.UserRegisterRequest;
import com.ragagent.entity.UserEntity;
import com.ragagent.mapper.UserMapper;
import com.ragagent.security.JwtService;
import com.ragagent.security.PasswordService;
import org.springframework.dao.DataIntegrityViolationException;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

@Service
public class AuthService {

    private final UserMapper userMapper;
    private final PasswordService passwordService;
    private final JwtService jwtService;

    public AuthService(UserMapper userMapper, PasswordService passwordService, JwtService jwtService) {
        this.userMapper = userMapper;
        this.passwordService = passwordService;
        this.jwtService = jwtService;
    }

    @Transactional
    public UserOut register(UserRegisterRequest request) {
        String email = request.email().trim();
        UserEntity existing = userMapper.selectOne(
                new LambdaQueryWrapper<UserEntity>().eq(UserEntity::getEmail, email)
        );
        if (existing != null) {
            throw ApiException.conflict("邮箱已被注册");
        }
        UserEntity user = new UserEntity();
        user.setEmail(email);
        user.setHashedPassword(passwordService.hash(request.password()));
        user.setName(request.name().trim());
        user.setIsActive(true);
        try {
            userMapper.insert(user);
        } catch (DataIntegrityViolationException ex) {
            throw ApiException.conflict("邮箱已被注册");
        }
        return UserOut.from(user);
    }

    public TokenResponse login(String email, String password) {
        if (email == null || email.isBlank() || password == null || password.isBlank()) {
            throw ApiException.unauthorized("邮箱或密码错误");
        }
        UserEntity user = userMapper.selectOne(
                new LambdaQueryWrapper<UserEntity>().eq(UserEntity::getEmail, email.trim())
        );
        if (user == null || !passwordService.verify(password, user.getHashedPassword())) {
            throw ApiException.unauthorized("邮箱或密码错误");
        }
        if (!Boolean.TRUE.equals(user.getIsActive())) {
            throw ApiException.forbidden("账号已禁用");
        }
        String token = jwtService.createAccessToken(user.getId());
        return TokenResponse.bearer(token, user);
    }
}
