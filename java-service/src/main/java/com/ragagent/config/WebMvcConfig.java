package com.ragagent.config;

import com.ragagent.security.CurrentUserArgumentResolver;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.context.annotation.Configuration;
import org.springframework.web.method.support.HandlerMethodArgumentResolver;
import org.springframework.web.servlet.config.annotation.CorsRegistry;
import org.springframework.web.servlet.config.annotation.ResourceHandlerRegistry;
import org.springframework.web.servlet.config.annotation.ViewControllerRegistry;
import org.springframework.web.servlet.config.annotation.WebMvcConfigurer;

@Configuration
public class WebMvcConfig implements WebMvcConfigurer {

    private static final Logger log = LoggerFactory.getLogger(WebMvcConfig.class);

    private final RagProperties properties;
    private final CurrentUserArgumentResolver currentUserArgumentResolver;

    public WebMvcConfig(RagProperties properties, CurrentUserArgumentResolver currentUserArgumentResolver) {
        this.properties = properties;
        this.currentUserArgumentResolver = currentUserArgumentResolver;
    }

    @Override
    public void addArgumentResolvers(List<HandlerMethodArgumentResolver> resolvers) {
        resolvers.add(currentUserArgumentResolver);
    }

    @Override
    public void addCorsMappings(CorsRegistry registry) {
        String[] origins = properties.getCorsOrigins().toArray(String[]::new);
        registry.addMapping("/**")
                .allowedOrigins(origins)
                .allowedMethods("*")
                .allowedHeaders("*")
                .allowCredentials(true);
    }

    @Override
    public void addResourceHandlers(ResourceHandlerRegistry registry) {
        if (properties.getStaticDir() == null || properties.getStaticDir().isBlank()) {
            return;
        }
        Path staticPath = Path.of(properties.getStaticDir()).toAbsolutePath().normalize();
        if (!Files.isDirectory(staticPath)) {
            log.warn("Static frontend directory not found: {}", staticPath);
            return;
        }
        String location = staticPath.toUri().toString();
        if (!location.endsWith("/")) {
            location = location + "/";
        }
        log.info("Serving demo frontend static assets from {}", location);
        registry.addResourceHandler("/demo/**")
                .addResourceLocations(location);
        registry.addResourceHandler("/**")
                .addResourceLocations(location);
    }

    @Override
    public void addViewControllers(ViewControllerRegistry registry) {
        registry.addViewController("/").setViewName("forward:/index.html");
        registry.addViewController("/demo").setViewName("forward:/index.html");
        registry.addViewController("/demo/").setViewName("forward:/index.html");
    }
}
