"""模型消息格式；不执行检索、工具或 Memory 更新。"""

from storage import canonical


class JSONFormatter:
    version = "json-messages-v1"

    def format(self, context, tools, system):
        return [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": canonical({"context": context, "tools": tools}),
            },
        ]
