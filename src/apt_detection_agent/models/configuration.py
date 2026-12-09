"""统一模型思考开关及恢复配置的边界，不维护Agent预算。"""

# 各模型家族对历史 assistant 思考字段的回传要求：required 缺失即被服务端拒绝，
# optional 可回传且缺失不报错，未登记家族按 ignore 处理（服务端忽略或本地模板自行处理）。
HISTORY_REASONING_POLICIES = {"deepseek": "required", "glm": "required", "qwen": "optional"}


def history_reasoning_policy(model):
    """按模型家族返回历史思考回传策略，只决定请求字段的保留，不改变生成开关。"""
    name = str(model or "").lower()
    for family, policy in HISTORY_REASONING_POLICIES.items():
        if name.startswith(family):
            return policy
    return "ignore"


def configure_thinking(settings, thinking=None, effort=None):
    """首次运行前绑定真实模型支持的思考选项，不伪造未声明的强度档位。"""
    if thinking not in {None, "on", "off"}:
        raise ValueError("INVALID_ARGUMENT: thinking must be on or off.")
    policy = settings["policy"]
    local = policy.get("kind", "api") == "local"
    glm = str(policy.get("wire_model", policy.get("model", ""))).lower().startswith("glm-5.3")
    if local:
        kwargs = settings["context"]["tokenizer"]["chat_template_kwargs"]
        levels = policy.get("reasoning_effort_levels") or ()
        if effort is not None:
            if not levels:
                raise ValueError("UNAVAILABLE: local Qwen supports a thinking switch, not reasoning-effort levels.")
            if effort not in levels:
                raise ValueError("INVALID_ARGUMENT: reasoning-effort must be one of " + ", ".join(levels) + ".")
            if thinking == "off":
                raise ValueError("INVALID_ARGUMENT: reasoning-effort requires thinking on.")
            kwargs["reasoning_effort"] = effort
        if thinking is not None:
            kwargs["enable_thinking"] = thinking == "on"
            if thinking == "off":
                kwargs.pop("reasoning_effort", None)
        return
    options = policy.setdefault("generation_options", {})
    if glm:
        if thinking == "off":
            raise ValueError("UNAVAILABLE: GLM-5.3 requires thinking; choose low, high or max reasoning effort.")
        if thinking is not None:
            options["thinking"] = {"type": "enabled"}
    elif thinking is not None:
        parameter = policy.get("thinking_parameter")
        if parameter not in {"thinking", "enable_thinking"}:
            raise ValueError("UNAVAILABLE: this model has no declared thinking switch.")
        options[parameter] = {"type": "enabled" if thinking == "on" else "disabled"} if parameter == "thinking" else thinking == "on"
    if effort is not None:
        if "reasoning_effort" not in options or effort not in {"low", "high", "max"}:
            raise ValueError("INVALID_ARGUMENT: reasoning-effort is unsupported; use this model's declared levels.")
        options["reasoning_effort"] = effort
    if thinking is not None:
        settings["context"]["tokenizer"]["chat_template_kwargs"]["enable_thinking"] = thinking == "on"


def validate_resume_options(resume, thinking, effort, overrides):
    """恢复沿用冻结的思考、后端和消融设置，拒绝点路径覆盖绕过。"""
    if resume and (thinking is not None or effort is not None or any(any(word in item.partition("=")[0] for word in ("thinking", "reasoning_effort", "ablations", "backend", "policy.vllm")) for item in overrides)):
        raise ValueError("UNAVAILABLE: --resume preserves frozen thinking, backend and ablation settings; omit these overrides.")
