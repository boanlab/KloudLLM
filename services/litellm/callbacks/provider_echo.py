"""Provider echo: keep OpenRouter's `provider` field in streamed chunks.

LiteLLM's OpenRouter stream parser rebuilds each chunk and drops the field
(non-streaming responses keep it); this patches the parser to carry it over.
Applied at callback construction in every worker; skipped with a warning if
LiteLLM's internals move.
"""
from __future__ import annotations

import logging
from typing import Any

from litellm.integrations.custom_logger import CustomLogger

log = logging.getLogger("litellm-provider-echo")

_PATCHED = "_kloudllm_provider_echo"


def apply() -> bool:
    """Patch the OpenRouter stream parser once; False when LiteLLM has no such parser."""
    try:
        from litellm.llms.openrouter.chat.transformation import (
            OpenRouterChatCompletionStreamingHandler as Handler,
        )
    except Exception as exc:  # noqa: BLE001 - a moved import must not stop the proxy
        log.warning("provider echo not applied: %s", exc)
        return False
    if getattr(Handler.chunk_parser, _PATCHED, False):
        return True
    original = Handler.chunk_parser

    def chunk_parser(self: Any, chunk: dict) -> Any:
        out = original(self, chunk)
        provider = chunk.get("provider") if isinstance(chunk, dict) else None
        if isinstance(provider, str) and provider:
            try:
                out.provider = provider
            except Exception:  # noqa: BLE001
                pass
        return out

    setattr(chunk_parser, _PATCHED, True)
    Handler.chunk_parser = chunk_parser
    return True


class ProviderEcho(CustomLogger):
    """Applies the patch when the callback is constructed."""

    def __init__(self) -> None:
        super().__init__()
        apply()


echo_instance = ProviderEcho()
