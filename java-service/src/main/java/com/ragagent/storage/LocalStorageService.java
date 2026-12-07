package com.ragagent.storage;

import com.ragagent.common.ApiException;
import com.ragagent.config.RagProperties;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.stereotype.Service;

@Service
@ConditionalOnProperty(name = "rag.storage.backend", havingValue = "local", matchIfMissing = true)
public class LocalStorageService implements StorageService {

    private static final Logger log = LoggerFactory.getLogger(LocalStorageService.class);

    private final Path rootDir;

    public LocalStorageService(RagProperties properties) {
        this.rootDir = Path.of(properties.getStorage().getLocalRoot()).toAbsolutePath().normalize();
        log.info("Storage backend: local ({})", this.rootDir);
    }

    private Path resolveSafePath(String key) {
        String cleaned = key.replaceFirst("^/+", "").replace("..", "_");
        Path full = rootDir.resolve(cleaned).toAbsolutePath().normalize();
        if (!full.startsWith(rootDir)) {
            throw ApiException.badRequest("非法存储键");
        }
        return full;
    }

    @Override
    public void upload(String key, byte[] data, String contentType) {
        try {
            Path target = resolveSafePath(key);
            Path parent = target.getParent();
            if (parent != null) {
                Files.createDirectories(parent);
            }
            Files.write(target, data);
        } catch (IOException ex) {
            throw new IllegalStateException("本地文件写入失败: " + key, ex);
        }
    }

    @Override
    public byte[] download(String key) {
        try {
            return Files.readAllBytes(resolveSafePath(key));
        } catch (IOException ex) {
            throw new IllegalStateException("本地文件读取失败: " + key, ex);
        }
    }

    @Override
    public void delete(String key) {
        try {
            Files.deleteIfExists(resolveSafePath(key));
        } catch (IOException ex) {
            log.warn("Failed to delete local object {}: {}", key, ex.getMessage());
        }
    }
}
