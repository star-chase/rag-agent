package com.ragagent.agent.tool;

/** 工具参数非法：消息由我们自己编写，可以安全地回给模型让它自我纠正。 */
public class ToolArgumentException extends RuntimeException {

    public ToolArgumentException(String message) {
        super(message);
    }
}
