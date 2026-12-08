package com.ragagent.storage;

import com.ragagent.common.ApiException;
import java.util.Map;
import java.util.UUID;

public interface StorageService {

    Map<String, String> ALLOWED_EXTENSIONS = Map.of(
            "pdf", "application/pdf",
            "md", "text/markdown",
            "txt", "text/plain"
    );

    void upload(String key, byte[] data, String contentType);

    byte[] download(String key);

    void delete(String key);

    static String guessFileType(String filename) {
        String ext = "";
        if (filename != null) {
            int idx = filename.lastIndexOf('.');
            if (idx >= 0 && idx < filename.length() - 1) {
                ext = filename.substring(idx + 1).toLowerCase();
            }
        }
        if (!ALLOWED_EXTENSIONS.containsKey(ext)) {
            throw ApiException.badRequest("不支持的文件类型 ." + ext + "，仅支持: md, pdf, txt");
        }
        return ext;
    }

    static String makeStorageKey(Long kbId, String filename) {
        String safeName = (filename == null || filename.isBlank())
                ? "unnamed"
                : filename.replace("\\", "_")
                        .replace("/", "_")
                        .replace("..", "_")
                        .replaceAll("[\\r\\n\\t\\x00]", "_");
        String uuid = UUID.randomUUID().toString().replace("-", "");
        return "kb/" + kbId + "/" + uuid + "/" + safeName;
    }
}
