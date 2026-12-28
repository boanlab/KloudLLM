"""Request guard: refuse body fields that let a caller reroute a request.

`user_config` builds a router from the caller's model list (any api_base, and
`os.environ/` keys resolved server-side); `fallbacks` reaches models outside the
team's list; `mock_*` skip the model. OpenRouter's own `models`, `route`,
`provider` and `transforms`, and `extra_body` (forwarded as is), would let
OpenRouter answer with another model than the one billed. `model_list` runs the
caller's own deployments; `*_cost_per_*` re-prices a model for the whole
process. Refused with 400 on every route before the request is routed.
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
})


class FieldNotAllowedError(Exception):
    """400 for a refused field, rendered like the gate's 429: LiteLLM overwrites
    error.code with the status, so the code travels in type and a header."""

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
