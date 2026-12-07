package com.ragagent.dto;

import com.ragagent.entity.UserEntity;
import jakarta.validation.constraints.Email;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.Size;
import java.time.OffsetDateTime;

public final class AuthDtos {

    private AuthDtos() {
    }

    public record UserRegisterRequest(
            @NotBlank(message = "邮箱不能为空")
            @Email(message = "邮箱格式不正确")
            String email,

            @NotBlank(message = "密码不能为空")
            @Size(min = 8, max = 64, message = "密码长度需在 8~64 之间")
            String password,

            @NotBlank(message = "名称不能为空")
            @Size(min = 1, max = 64, message = "名称长度需在 1~64 之间")
            String name
    ) {
    }

    public record UserLoginRequest(
            @NotBlank(message = "邮箱不能为空")
            @Email(message = "邮箱格式不正确")
            String email,

            @NotBlank(message = "密码不能为空")
            String password
    ) {
    }

    public record UserOut(
            Long id,
            String email,
            String name,
            Boolean isActive,
            OffsetDateTime createdAt
    ) {
        public static UserOut from(UserEntity entity) {
            return new UserOut(
                    entity.getId(),
                    entity.getEmail(),
                    entity.getName(),
                    entity.getIsActive(),
                    entity.getCreatedAt()
            );
        }
    }

    public record TokenResponse(
            String accessToken,
            String tokenType,
            UserOut user
    ) {
        public static TokenResponse bearer(String token, UserEntity user) {
            return new TokenResponse(token, "bearer", UserOut.from(user));
        }
    }
}
