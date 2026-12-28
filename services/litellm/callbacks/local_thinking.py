"""Local thinking: a request's thinking switch reaches the local Qwen template.

The local chat models start with thinking off (`--default-chat-template-kwargs`).
Anthropic `thinking`, OpenAI `reasoning_effort` and Responses `reasoning.effort` reach vLLM only as
`reasoning_effort`, which the Qwen template ignores; this sets
`chat_template_kwargs.enable_thinking` from them for `local/*` models. A request
that sets `chat_template_kwargs` itself is left alone.

Not on a streamed /v1/messages request: LiteLLM 1.83.7's Anthropic stream puts
the reasoning deltas inside a text block, which Claude Code rejects and then
re-sends the whole turn unstreamed. There thinking stays off. On /v1/responses
LiteLLM does not forward the switch at all.
"""
from __future__ import annotations

from typing import Any, Optional, Union

from litellm.integrations.custom_logger import CustomLogger

LOCAL_PREFIX = "local/"

_OFF_EFFORTS = frozenset({"none", "minimal"})


def thinking_switch(data: dict) -> Optional[bool]:
    """True/False from the request's thinking fields; None when it names neither."""
    thinking = data.get("thinking")
    if isinstance(thinking, dict) and thinking.get("type") in ("enabled", "adaptive"):
        return True
    if isinstance(thinking, dict) and thinking.get("type") == "disabled":
        return False
    effort = data.get("reasoning_effort")
    reasoning = data.get("reasoning")
    if not effort and isinstance(reasoning, dict):
        effort = reasoning.get("effort")
    if isinstance(effort, str) and effort:
        return effort not in _OFF_EFFORTS
    return None


#: LiteLLM's call type for /v1/messages
ANTHROPIC_MESSAGES = "anthropic_messages"


def apply(data: Any, call_type: str = "") -> bool:
    """Set enable_thinking on a local model's request; True when changed."""
    if not isinstance(data, dict):
        return False
    model = data.get("model")
    if not isinstance(model, str) or not model.startswith(LOCAL_PREFIX):
        return False
    if "chat_template_kwargs" in data:
        return False
    switch = thinking_switch(data)
    if switch is None:
        return False
    if switch and call_type == ANTHROPIC_MESSAGES and data.get("stream"):
        return False
    data["chat_template_kwargs"] = {"enable_thinking": switch}
    return True


class LocalThinking(CustomLogger):
    async def async_pre_call_hook(
        self,
        user_api_key_dict: Any,
        cache: Any,
        data: dict,
        call_type: str,
    ) -> Optional[Union[Exception, str, dict]]:
        return data if apply(data, str(call_type or "")) else None


thinking_instance = LocalThinking()
