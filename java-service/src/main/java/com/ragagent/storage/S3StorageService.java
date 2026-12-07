package com.ragagent.storage;

import com.ragagent.config.RagProperties;
import io.minio.GetObjectArgs;
import io.minio.MinioClient;
import io.minio.PutObjectArgs;
import io.minio.RemoveObjectArgs;
import java.io.ByteArrayInputStream;
import java.io.InputStream;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.stereotype.Service;

@Service
@ConditionalOnProperty(name = "rag.storage.backend", havingValue = "s3")
public class S3StorageService implements StorageService {

    private static final Logger log = LoggerFactory.getLogger(S3StorageService.class);

    private final MinioClient minioClient;
    private final String bucket;

    public S3StorageService(RagProperties properties) {
        RagProperties.Storage.S3 s3 = properties.getStorage().getS3();
        this.minioClient = MinioClient.builder()
                .endpoint(s3.getEndpoint())
                .credentials(s3.getAccessKey(), s3.getSecretKey())
                .build();
        this.bucket = s3.getBucket();
        log.info("Storage backend: s3 ({}, bucket={})", s3.getEndpoint(), this.bucket);
    }

    @Override
    public void upload(String key, byte[] data, String contentType) {
        try (ByteArrayInputStream in = new ByteArrayInputStream(data)) {
            minioClient.putObject(PutObjectArgs.builder()
                    .bucket(bucket)
                    .object(key)
                    .stream(in, data.length, -1)
                    .contentType(contentType != null ? contentType : "application/octet-stream")
                    .build());
        } catch (Exception ex) {
            throw new IllegalStateException("S3 文件上传失败: " + key, ex);
        }
    }

    @Override
    public byte[] download(String key) {
        try (InputStream in = minioClient.getObject(GetObjectArgs.builder()
                .bucket(bucket)
                .object(key)
                .build())) {
            return in.readAllBytes();
        } catch (Exception ex) {
            throw new IllegalStateException("S3 文件下载失败: " + key, ex);
        }
    }

    @Override
    public void delete(String key) {
        try {
            minioClient.removeObject(RemoveObjectArgs.builder()
                    .bucket(bucket)
                    .object(key)
                    .build());
        } catch (Exception ex) {
            log.warn("Failed to delete S3 object {}: {}", key, ex.getMessage());
        }
    }
}
