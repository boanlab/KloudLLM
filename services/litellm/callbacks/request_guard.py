"""Request guard: 400 field_not_allowed for body fields that reroute, re-price or mock a request.

Also `max_chunks_per_doc`, which LiteLLM's vLLM rerank route answers with a 500.
"""
from __future__ import annotations

import logging
from typing import Any, Optional, Union

from litellm.integrations.custom_logger import CustomLogger

log = logging.getLogger("litellm-request-guard")

ERROR_CODE = "field_not_allowed"

REFUSED = frozenset({
    "user_config",
    "model_list",
    "fallbacks",
    "context_window_fallbacks",
    "content_policy_fallbacks",
    "mock_testing_fallbacks",
    "mock_response",
    "mock_timeout",
    "api_base",
    "base_url",
    "api_key",
    "custom_llm_provider",
    "extra_body",
    "models",
    "route",
    "provider",
    "transforms",
    # Not rerouting: a 400 in place of the rerank route's 500
    "max_chunks_per_doc",
})


class FieldNotAllowedError(Exception):
    """400 for a refused field; error code in type and header (LiteLLM overwrites error.code)."""

    def __init__(self, field: str) -> None:
        self.message = f"request field {field!r} is not allowed"
        super().__init__(self.message)
        self.status_code = 400
        self.code = ERROR_CODE
        self.type = ERROR_CODE
        self.param = field
        self.headers = {"X-KloudLLM-Error": ERROR_CODE}


def refused_field(data: Any) -> Optional[str]:
    """The first refused field in the request body."""
    if not isinstance(data, dict):
        return None
    return next((k for k in data
                 if k in REFUSED or str(k).startswith("mock_") or "_cost_per_" in str(k)), None)


class RequestGuard(CustomLogger):
    async def async_pre_call_hook(
        self,
        user_api_key_dict: Any,
        cache: Any,
        data: dict,
        call_type: str,
    ) -> Optional[Union[Exception, str, dict]]:
        field = refused_field(data)
        if field:
            log.warning("request guard: refused field %s", field)
            raise FieldNotAllowedError(field)
        return None


guard_instance = RequestGuard()
