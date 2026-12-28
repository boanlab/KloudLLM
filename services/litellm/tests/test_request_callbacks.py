"""request_guard (refused fields) and local_thinking (enable_thinking for local/*)."""
from __future__ import annotations

import asyncio
import importlib
import sys
import types

import pytest


def _load(monkeypatch: pytest.MonkeyPatch, name: str):
    stubs = {
        "litellm": types.ModuleType("litellm"),
        "litellm.integrations": types.ModuleType("litellm.integrations"),
        "litellm.integrations.custom_logger": types.ModuleType("litellm.integrations.custom_logger"),
    }
    stubs["litellm.integrations.custom_logger"].CustomLogger = type("CustomLogger", (), {})
    for mod_name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, mod_name, mod)
    full = f"services.litellm.callbacks.{name}"
    monkeypatch.delitem(sys.modules, full, raising=False)
    return importlib.import_module(full)


@pytest.fixture
def guard(monkeypatch: pytest.MonkeyPatch):
    return _load(monkeypatch, "request_guard")


@pytest.fixture
def thinking(monkeypatch: pytest.MonkeyPatch):
    return _load(monkeypatch, "local_thinking")


@pytest.mark.parametrize("field", ["user_config", "fallbacks", "mock_response", "api_base", "api_key",
                                   "models", "route", "provider", "extra_body", "custom_llm_provider",
                                   "model_list", "input_cost_per_token", "output_cost_per_second",
                                   "mock_tool_calls", "mock_delay"])
def test_rerouting_fields_are_refused_with_400(guard, field) -> None:
    data = {"model": "local/x", "messages": [], field: {}}
    with pytest.raises(guard.FieldNotAllowedError) as info:
        asyncio.run(guard.guard_instance.async_pre_call_hook(None, None, data, "completion"))
    assert info.value.status_code == 400
    assert info.value.param == field
    # LiteLLM overwrites error.code with the status; type and header carry the code
    assert info.value.type == "field_not_allowed"
    assert info.value.headers == {"X-KloudLLM-Error": "field_not_allowed"}


def test_an_ordinary_request_passes_the_guard(guard) -> None:
    data = {"model": "local/x", "messages": [], "metadata": {"tags": []}, "temperature": 0.2}
    assert asyncio.run(guard.guard_instance.async_pre_call_hook(None, None, data, "completion")) is None


@pytest.mark.parametrize(("fields", "expected"), [
    ({"thinking": {"type": "enabled", "budget_tokens": 1024}}, True),
    ({"thinking": {"type": "disabled"}}, False),
    ({"reasoning_effort": "high"}, True),
    ({"reasoning_effort": "none"}, False),
    ({"reasoning": {"effort": "medium"}}, True),
])
def test_thinking_fields_switch_the_local_template(thinking, fields, expected) -> None:
    data = {"model": "local/qwen3.8-27b", **fields}
    assert thinking.apply(data)
    assert data["chat_template_kwargs"] == {"enable_thinking": expected}


@pytest.mark.parametrize("data", [
    {"model": "qwen/qwen3.8-27b", "reasoning_effort": "high"},
    {"model": "local/qwen3.8-27b"},
    {"model": "local/qwen3.8-27b", "reasoning_effort": "high",
     "chat_template_kwargs": {"enable_thinking": False}},
])
def test_other_requests_are_left_alone(thinking, data) -> None:
    before = dict(data)
    assert not thinking.apply(data)
    assert data == before


def test_a_streamed_anthropic_request_keeps_thinking_off(thinking) -> None:
    # LiteLLM's Anthropic stream would put the reasoning inside a text block
    data = {"model": "local/qwen3.8-27b", "stream": True, "thinking": {"type": "enabled", "budget_tokens": 1024}}
    assert not thinking.apply(data, "anthropic_messages")
    assert "chat_template_kwargs" not in data
    unstreamed = {"model": "local/qwen3.8-27b", "thinking": {"type": "enabled", "budget_tokens": 1024}}
    assert thinking.apply(unstreamed, "anthropic_messages")
    streamed_chat = {"model": "local/qwen3.8-27b", "stream": True, "reasoning_effort": "high"}
    assert thinking.apply(streamed_chat, "acompletion")
