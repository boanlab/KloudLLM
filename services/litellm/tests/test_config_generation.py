from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import textwrap
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
GENERATOR = ROOT / "scripts" / "gen-litellm-config.sh"
FALLBACK_MARKER = "  # >>> KLOUDLLM_FALLBACKS_START"
BASH = shutil.which("bash") or "bash"


def _require_associative_array_bash() -> None:
    version = subprocess.run(
        [BASH, "-c", 'printf "%s" "${BASH_VERSINFO[0]}"'],
        text=True,
        capture_output=True,
        check=False,
    )
    if version.returncode != 0 or int(version.stdout or "0") < 4:
        pytest.skip("gen-litellm-config.sh targets Linux and requires Bash 4+")


def _fake_curl(bin_dir: Path) -> None:
    curl = bin_dir / "curl"
    curl.write_text(
        textwrap.dedent(
            """\
            #!/bin/sh
            url=""; out=""; prev=""
            for arg in "$@"; do
              case "$arg" in http://*|https://*) url="$arg" ;; esac
              [ "$prev" = "-o" ] && out="$arg"
              prev="$arg"
            done
            # Writes a fixture where curl was told to (-o), else to stdout; exit 22 when absent
            serve() {
              [ -n "$1" ] && [ -f "$1" ] || exit 22
              if [ -n "$out" ]; then cat "$1" > "$out"; else cat "$1"; fi
              exit 0
            }
            case "$url" in
              *qwen.test*/v1/models)
                printf '%s\n' '{"data":[{"id":"local/qwen3.8-27b","max_model_len":65536}]}' ;;
              *qwen.test*/version)
                printf '%s\n' '{"version":"0.33.0"}' ;;
              *qwen.test*/metrics)
                printf '%s\n' 'vllm:cache_config_info{block_size="16",cache_dtype="fp8",engine="0"} 1.0' ;;
              *flash.test*/v1/models)
                printf '%s\n' '{"data":[{"id":"local/qwen3.8-flash","max_model_len":131072}]}' ;;
              *other.test*/v1/models)
                printf '%s\n' '{"data":[{"id":"Org/Other-7B","max_model_len":32768}]}' ;;
              *bge.test*/v1/models)
                printf '%s\n' '{"data":[{"id":"local/bge-m3","max_model_len":8192}]}' ;;
              *bge2.test*/v1/models)
                printf '%s\n' '{"data":[{"id":"BAAI/bge-m3","max_model_len":8192}]}' ;;
              *whisper.test*/v1/models)
                printf '%s\n' '{"data":[{"id":"local/whisper-large-v3","max_model_len":448}]}' ;;
              *openrouter.ai/api/v1/endpoints/zdr*)
                serve "${KLOUDLLM_FAKE_OR_ZDR:-}" ;;
              *openrouter.ai/api/v1/models/*/endpoints*)
                slug="${url#*api/v1/models/}"; slug="${slug%/endpoints*}"
                serve "${KLOUDLLM_FAKE_OR_ENDPOINTS_DIR:-/nonexistent}/$(printf '%s' "$slug" | sed 's#/#__#g').json" ;;
              *openrouter.ai/api/v1/models)
                if [ -n "${KLOUDLLM_FAKE_OR_CATALOGUE:-}" ]; then serve "$KLOUDLLM_FAKE_OR_CATALOGUE"; fi
                printf '%s\n' '{"data":[]}' | { if [ -n "$out" ]; then cat > "$out"; else cat; fi; } ;;
              *openrouter.ai*)
                if [ -n "${KLOUDLLM_FAKE_OR_CATALOGUE:-}" ]; then cat "$KLOUDLLM_FAKE_OR_CATALOGUE"
                else printf '%s\n' '{"data":[]}'; fi ;;
              *) exit 22 ;;
            esac
            """
        )
    )
    curl.chmod(curl.stat().st_mode | stat.S_IXUSR)


def _base_config(store_prompts: str | None = "false") -> str:
    prompt_setting = (
        "" if store_prompts is None else f"  store_prompts_in_spend_logs: {store_prompts}\n"
    )
    return textwrap.dedent(
        f"""\
        model_list:
          # >>> KLOUDLLM_AUTOGEN_START
          # <<< KLOUDLLM_AUTOGEN_END
        router_settings:
          # >>> KLOUDLLM_FALLBACKS_START
          fallbacks: []
          # <<< KLOUDLLM_FALLBACKS_END
        general_settings:
          master_key: os.environ/LITELLM_MASTER_KEY
          store_model_in_db: false
        {prompt_setting.rstrip()}
        litellm_settings:
          drop_params: true
        """
    )


def _run_generator(
    tmp_path: Path,
    *,
    with_vllm: bool,
    with_openrouter: bool,
    include_all_classes: bool = False,
    dry_run: bool = True,
    store_prompts: str | None = "false",
    general_extra: str = "",
    litellm_extra: str = "",
    extra_env: dict[str, str] | None = None,
    env_values: dict[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess[str], Path]:
    _require_associative_array_bash()
    env_file = tmp_path / ".env"
    config_file = tmp_path / "config.yaml"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _fake_curl(bin_dir)

    values = {
        "OPENROUTER_API_KEY": "test-openrouter-key" if with_openrouter else "",
        "NODE_API_KEY": "node-test-key",
        "VLLM_ENDPOINTS": ",".join(
            (["qwen3.8-27b=http://qwen.test:8000"] if with_vllm else [])
            + (["bge-m3=http://bge.test:8000"] if include_all_classes else [])
        ),
    }
    values.update(env_values or {})
    env_file.write_text("".join(f"{key}={value}\n" for key, value in values.items()))
    config_file.write_text(
        _base_config(store_prompts).replace(
            "litellm_settings:\n", f"{general_extra}litellm_settings:\n{litellm_extra}")
    )

    env = os.environ.copy()
    env.update(
        {
            "KLOUDLLM_ENV_FILE": str(env_file),
            "KLOUDLLM_LITELLM_CONFIG_FILE": str(config_file),
            "PATH": f"{bin_dir}:{env['PATH']}",
            **(extra_env or {}),
        }
    )
    args = [BASH, str(GENERATOR)]
    if dry_run:
        args.append("--dry-run")
    result = subprocess.run(
        args,
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result, config_file


def _parse_dry_run(output: str) -> tuple[list[dict], list[dict]]:
    section, fallback_section = output.split(FALLBACK_MARKER, 1)
    model_doc = yaml.safe_load("model_list:\n" + section) or {}
    router_doc = yaml.safe_load(
        "router_settings:\n" + FALLBACK_MARKER + fallback_section
    ) or {}
    models = model_doc.get("model_list") or []
    fallbacks = (router_doc.get("router_settings") or {}).get("fallbacks") or []
    return models, fallbacks


@pytest.mark.parametrize(
    ("with_vllm", "with_openrouter"),
    [(False, False), (False, True), (True, False), (True, True)],
)
def test_local_and_twin_follow_deployment_and_key(
    tmp_path: Path, with_vllm: bool, with_openrouter: bool
) -> None:
    """local/<id> exactly where a server runs it; the OpenRouter twin wherever there is a
    key, visible, and named by the local entry; no router fallbacks either way."""
    result, _ = _run_generator(tmp_path, with_vllm=with_vllm, with_openrouter=with_openrouter)
    models, fallbacks = _parse_dry_run(result.stdout)
    by_name = {model["model_name"]: model for model in models}

    local = by_name.get("local/qwen3.8-27b")
    assert (local is not None) is with_vllm
    if local is not None:
        params, info = local["litellm_params"], local["model_info"]
        assert params["model"] == "hosted_vllm/local/qwen3.8-27b"
        assert params["api_key"] == "os.environ/NODE_API_KEY"
        assert info["input_cost_per_token"] == 0 and info["output_cost_per_token"] == 0
        assert info.get("kloudllm_openrouter_twin") == ("qwen/qwen3.8-27b" if with_openrouter else None)
    twin = by_name.get("qwen/qwen3.8-27b")
    assert (twin is not None) is with_openrouter
    if twin is not None:
        assert "kloudllm_hidden" not in twin["model_info"]
        assert twin["model_info"]["supports_function_calling"] is True
        assert twin["model_info"]["input_cost_per_token"] > 0
    assert fallbacks == []


def test_the_27b_deployment_defaults_to_a_presence_penalty(tmp_path: Path) -> None:
    """Callers that send none get 1.0 on the vLLM 27B; the OpenRouter twin is left alone."""
    result, _ = _run_generator(tmp_path, with_vllm=True, with_openrouter=True)
    models, _ = _parse_dry_run(result.stdout)
    by_name = {model["model_name"]: model for model in models}
    assert by_name["local/qwen3.8-27b"]["litellm_params"]["presence_penalty"] == 1.0
    assert "presence_penalty" not in by_name["qwen/qwen3.8-27b"]["litellm_params"]


_WITH_FLASH = {"VLLM_ENDPOINTS": "qwen3.8-27b=http://qwen.test:8000,qwen3.8-flash=http://flash.test:8004"}


def test_the_flash_deployment_defaults_to_a_temperature(tmp_path: Path) -> None:
    """Callers that send none get 0.4 on the vLLM flash; the 27B and the twin are left alone."""
    result, _ = _run_generator(
        tmp_path, with_vllm=True, with_openrouter=True, env_values=_WITH_FLASH
    )
    models, _ = _parse_dry_run(result.stdout)
    by_name = {model["model_name"]: model for model in models}
    assert by_name["local/qwen3.8-flash"]["litellm_params"]["temperature"] == 0.4
    for name in ("local/qwen3.8-27b", "qwen/qwen3.8-flash"):
        assert "temperature" not in by_name[name]["litellm_params"]


def test_regeneration_disables_existing_prompt_storage_without_losing_config(
    tmp_path: Path,
) -> None:
    _, config_file = _run_generator(
        tmp_path,
        with_vllm=False,
        with_openrouter=False,
        dry_run=False,
        store_prompts="true",
    )
    generated = yaml.safe_load(config_file.read_text())

    assert generated["general_settings"]["store_prompts_in_spend_logs"] is False
    assert generated["litellm_settings"]["drop_params"] is True
    assert "model_list" in generated
    assert generated["router_settings"]["fallbacks"] == []


def test_regeneration_adds_missing_prompt_storage_guard(tmp_path: Path) -> None:
    _, config_file = _run_generator(
        tmp_path,
        with_vllm=False,
        with_openrouter=False,
        dry_run=False,
        store_prompts=None,
    )

    generated = yaml.safe_load(config_file.read_text())

    assert generated["general_settings"]["store_prompts_in_spend_logs"] is False
    assert generated["litellm_settings"]["drop_params"] is True


@pytest.mark.parametrize("kept", [[], ["/own/route"]])
def test_regeneration_removes_keyless_video_routes(tmp_path: Path, kept: list[str]) -> None:
    paths = ["/orvideo/submit/veo/4k/a/4", *kept, "/orvideo/job"]
    _, config_file = _run_generator(
        tmp_path,
        with_vllm=False,
        with_openrouter=False,
        dry_run=False,
        general_extra="  # Video: /orvideo/submit/<model>\n  pass_through_endpoints:\n"
        + "".join(f'    - {{ path: "{p}", target: "https://example.com" }}\n' for p in paths),
    )
    text = config_file.read_text()
    general = yaml.safe_load(text)["general_settings"]

    assert "orvideo" not in text
    assert [e["path"] for e in general.get("pass_through_endpoints", [])] == kept
    assert ("pass_through_endpoints" in general) is bool(kept)


def test_regeneration_removes_block_style_video_routes(tmp_path: Path) -> None:
    _, config_file = _run_generator(
        tmp_path,
        with_vllm=False,
        with_openrouter=False,
        dry_run=False,
        general_extra="  pass_through_endpoints:\n"
        "    - path: /orvideo/submit/veo\n"
        "      target: https://example.com\n"
        "      headers:\n"
        "        Authorization: x\n"
        "    - path: /own/route\n"
        "      target: https://example.com\n",
    )
    text = config_file.read_text()

    assert "orvideo" not in text
    assert [e["path"] for e in yaml.safe_load(text)["general_settings"]["pass_through_endpoints"]] == [
        "/own/route"]


def test_regeneration_keeps_a_list_at_the_key_indent(tmp_path: Path) -> None:
    _, config_file = _run_generator(
        tmp_path,
        with_vllm=False,
        with_openrouter=False,
        dry_run=False,
        general_extra="  pass_through_endpoints:\n"
        '  - { path: "/orvideo/job", target: "https://example.com" }\n'
        '  - { path: "/own/route", target: "https://example.com" }\n',
    )
    text = config_file.read_text()
    general = yaml.safe_load(text)["general_settings"]

    assert "orvideo" not in text
    assert [e["path"] for e in general["pass_through_endpoints"]] == ["/own/route"]
    assert general["master_key"] == "os.environ/LITELLM_MASTER_KEY"


@pytest.mark.parametrize("rpm, tpm, expected", [
    (500, 1000000, (5000, 10000000)),   # the earlier defaults move up
    (800, 1000000, (800, 10000000)),    # an operator's own value stays
])
def test_regeneration_raises_the_earlier_default_key_ceilings(
    tmp_path: Path, rpm: int, tpm: int, expected: tuple[int, int],
) -> None:
    _, config_file = _run_generator(
        tmp_path, with_vllm=False, with_openrouter=False, dry_run=False,
        litellm_extra=f"  upperbound_key_generate_params:\n    max_budget: 9999\n"
        f"    tpm_limit: {tpm}\n    rpm_limit: {rpm}\n",
    )
    ub = yaml.safe_load(config_file.read_text())["litellm_settings"]["upperbound_key_generate_params"]

    assert (ub["rpm_limit"], ub["tpm_limit"]) == expected
    assert ub["max_budget"] == 9999


@pytest.mark.parametrize("extra, mode", [
    ("", 0o644),
    ('  pass_through_endpoints:\n    - path: /x\n      target: https://example.com\n'
     '      headers:\n        Authorization: "Bearer os.environ/X_KEY"\n', 0o644),
    ("  database_url: postgres://u:secret@db/x\n", 0o600),
    ('  pass_through_endpoints:\n    - { path: /x, target: "https://e.com", '
     'headers: { Authorization: "Bearer sk-live" } }\n', 0o600),
    ("  redis_password: hunter2\n", 0o600),
])
def test_the_config_is_world_readable_only_without_literal_secrets(
    tmp_path: Path, extra: str, mode: int,
) -> None:
    result, config_file = _run_generator(
        tmp_path, with_vllm=False, with_openrouter=False, dry_run=False, general_extra=extra,
    )
    assert config_file.stat().st_mode & 0o777 == mode
    assert ("literal secret" in result.stderr + result.stdout) is (mode == 0o600)


def test_a_full_generated_config_is_world_readable(tmp_path: Path) -> None:
    _, config_file = _run_generator(
        tmp_path, with_vllm=True, with_openrouter=True, include_all_classes=True, dry_run=False,
    )
    assert config_file.stat().st_mode & 0o777 == 0o644


GUARD = "callbacks.request_guard.guard_instance"
THINKING = "callbacks.local_thinking.thinking_instance"
GATE = "callbacks.concurrency_gate.gate_instance"


@pytest.mark.parametrize("existing, expected", [
    ("", [GUARD, THINKING]),
    (f'  callbacks:\n    # gate\n    - "{GATE}"\n', [GUARD, THINKING, GATE]),
    (f'  callbacks: ["{GATE}"]\n', [GUARD, THINKING, GATE]),
    (f'  callbacks:\n    - "{GUARD}"\n    - "{GATE}"\n', [GUARD, THINKING, GATE]),
    (f'  callbacks:\n    - "{GUARD}"\n    - "{THINKING}"\n    - "{GATE}"\n', [GUARD, THINKING, GATE]),
    (f'  callbacks:\n    # - "{GUARD}"\n    - "{GATE}"\n', [GUARD, THINKING, GATE]),
    (f'  callbacks:\n  - "{GATE}"\n', [GUARD, THINKING, GATE]),
    ("  callbacks: null\n", [GUARD, THINKING]),
    ("  callbacks: ~\n", [GUARD, THINKING]),
])
def test_regeneration_adds_the_request_callbacks_an_older_config_lacks(
    tmp_path: Path, existing: str, expected: list[str],
) -> None:
    _, config_file = _run_generator(
        tmp_path, with_vllm=False, with_openrouter=False, dry_run=False, litellm_extra=existing,
    )
    settings = yaml.safe_load(config_file.read_text())["litellm_settings"]

    assert settings["callbacks"] == expected
    assert settings["drop_params"] is True


def test_config_example_disables_prompt_and_response_storage() -> None:
    config = yaml.safe_load((ROOT / "services/litellm/config.yaml.example").read_text())

    assert config["general_settings"]["store_prompts_in_spend_logs"] is False


_EVERY_KIND = {
    "NODE_ENDPOINTS": (
        "whisper-large-v3=http://whisper.test:9000,bge-m3=http://bge.test:8003,"
        "bge-reranker-v2-m3=http://rerank.test:8009,qwen3-tts=http://tts.test:8094"
    ),
    "NODE_IMAGE_ENDPOINTS": (
        "z-image-turbo=http://img.test:8091,qwen-image-edit-2511=http://img.test:8093"
    ),
}


def test_every_kind_of_local_model_registers_on_its_standard_route(tmp_path: Path) -> None:
    """Transcription, speech, embedding, rerank and image models all register as local/<id>,
    straight to the node, with the node key and zero cost."""
    result, _ = _run_generator(
        tmp_path, with_vllm=True, with_openrouter=True, env_values=_EVERY_KIND,
    )
    models, _ = _parse_dry_run(result.stdout)
    by_name = {m["model_name"]: m for m in models}
    expected = {
        "local/whisper-large-v3": ("openai/local/whisper-large-v3", "http://whisper.test:9000/v1", "audio_transcription"),
        "local/qwen3-tts": ("openai/local/qwen3-tts", "http://tts.test:8094/v1", "audio_speech"),
        "local/bge-m3": ("hosted_vllm/local/bge-m3", "http://bge.test:8003/v1", "embedding"),
        "local/bge-reranker-v2-m3": ("hosted_vllm/local/bge-reranker-v2-m3", "http://rerank.test:8009/v1", "rerank"),
        "local/z-image-turbo": ("openai/local/z-image-turbo", "http://img.test:8091/v1", "image_generation"),
        "local/qwen-image-edit-2511": ("openai/local/qwen-image-edit-2511", "http://img.test:8093/v1", "image_generation"),
    }
    for name, (model, base, mode) in expected.items():
        entry = by_name[name]
        assert entry["litellm_params"]["model"] == model
        assert entry["litellm_params"]["api_base"] == base
        assert entry["litellm_params"]["api_key"] == "os.environ/NODE_API_KEY"
        assert entry["model_info"]["mode"] == mode
        assert entry["model_info"]["input_cost_per_token"] == 0
        assert "kloudllm_openrouter_twin" not in entry["model_info"]
    assert by_name["local/z-image-turbo"]["model_info"]["kloudllm_draws_images"] is True
    assert by_name["local/qwen-image-edit-2511"]["model_info"]["kloudllm_edits_images"] is True


def test_a_model_on_several_nodes_registers_one_entry_per_server(tmp_path: Path) -> None:
    result, _ = _run_generator(
        tmp_path, with_vllm=False, with_openrouter=False,
        env_values={
            "NODE_IMAGE_ENDPOINTS": "z-image-turbo=http://gpu-1:8091,z-image-turbo=http://gpu-2:8091",
            "IMAGE_ENDPOINTS": "z-image-turbo=http://gpu-3:8091",
        },
    )
    models, _ = _parse_dry_run(result.stdout)
    bases = sorted(m["litellm_params"]["api_base"] for m in models if m["model_name"] == "local/z-image-turbo")
    assert bases == ["http://gpu-1:8091/v1", "http://gpu-2:8091/v1", "http://gpu-3:8091/v1"]


def test_an_unlisted_model_in_an_image_list_registers_as_an_image_model(tmp_path: Path) -> None:
    result, _ = _run_generator(
        tmp_path, with_vllm=False, with_openrouter=False,
        env_values={"IMAGE_ENDPOINTS": "my-painter=http://paint.test:8091"},
    )
    models, _ = _parse_dry_run(result.stdout)
    entry = next(m for m in models if m["model_name"] == "local/my-painter")
    assert entry["litellm_params"]["model"] == "openai/local/my-painter"
    assert entry["model_info"]["mode"] == "image_generation"
    assert entry["model_info"]["kloudllm_draws_images"] is True


def test_no_server_registers_no_local_model(tmp_path: Path) -> None:
    result, _ = _run_generator(tmp_path, with_vllm=False, with_openrouter=True)
    models, _ = _parse_dry_run(result.stdout)
    assert not [m for m in models if m["model_name"].startswith("local/")]


def test_an_openrouter_model_that_takes_an_effort_says_so(tmp_path: Path) -> None:
    """Without supports_reasoning, drop_params discards a caller's reasoning_effort."""
    catalogue = tmp_path / "catalogue.json"
    catalogue.write_text(json.dumps({"data": [
        {"id": "z-ai/glm-5.3-flash", "pricing": {"prompt": "0", "completion": "0"},
         "supported_parameters": ["reasoning", "reasoning_effort", "tools"],
         "reasoning": {"mandatory": True, "supported_efforts": ["max", "high", "low"],
                       "default_effort": "max"}},
        {"id": "z-ai/glm-5.3", "pricing": {"prompt": "0", "completion": "0"},
         "supported_parameters": ["tools"]},
    ]}))
    result, _ = _run_generator(
        tmp_path, with_vllm=False, with_openrouter=True,
        extra_env={"KLOUDLLM_FAKE_OR_CATALOGUE": str(catalogue)},
    )
    models, _ = _parse_dry_run(result.stdout)
    by_name = {model["model_name"]: model["model_info"] for model in models}

    flash = by_name["z-ai/glm-5.3-flash"]
    assert flash["supports_reasoning"] is True
    assert flash["kloudllm_reasoning_efforts"] == ["max", "high", "low"]
    assert flash["kloudllm_reasoning_default"] == "max"
    assert flash["kloudllm_reasoning_mandatory"] is True
    # No effort in the catalogue: nothing claimed
    assert "supports_reasoning" not in by_name["z-ai/glm-5.3"]
    assert "kloudllm_reasoning_efforts" not in by_name["z-ai/glm-5.3"]


def _catalogue() -> list[dict]:
    return yaml.safe_load((ROOT / "kloudllm" / "models.yaml").read_text())["models"]


def _chat_entries() -> list[dict]:
    return [
        e for e in _catalogue()
        if (e.get("api") or {"generate": "chat"}.get(e.get("runner") or "generate")) == "chat"
    ]


def test_every_chat_model_in_the_catalogue_registers_from_its_endpoint(tmp_path: Path) -> None:
    """A catalogue chat model named in NODE_ENDPOINTS registers with its cap and names its twin."""
    entries = _chat_entries()
    endpoints = ",".join(f"{e['id']}=http://down-{i}.test:8000" for i, e in enumerate(entries))
    result, _ = _run_generator(
        tmp_path, with_vllm=False, with_openrouter=True,
        env_values={"NODE_ENDPOINTS": endpoints},
    )
    models, _ = _parse_dry_run(result.stdout)
    by_name = {m["model_name"]: m for m in models}
    for e in entries:
        entry = by_name[f"local/{e['id']}"]
        assert entry["litellm_params"]["model"] == f"hosted_vllm/local/{e['id']}"
        assert entry["model_info"]["kloudllm_max_inflight"] == e.get("max_inflight", 256)
        if e.get("openrouter"):
            assert entry["model_info"]["kloudllm_openrouter_twin"] == e["openrouter"]
            assert e["openrouter"] in by_name


def test_an_unlisted_model_found_at_a_bare_endpoint_registers_as_chat(tmp_path: Path) -> None:
    """A bare URL is asked what it serves; a name outside the catalogue keeps its served id."""
    result, _ = _run_generator(
        tmp_path, with_vllm=False, with_openrouter=True,
        env_values={"VLLM_ENDPOINTS": "http://other.test:8000, http://qwen.test:8000"},
    )
    models, _ = _parse_dry_run(result.stdout)
    by_name = {m["model_name"]: m for m in models}

    other = by_name["local/Other-7B"]
    assert other["litellm_params"]["model"] == "hosted_vllm/Org/Other-7B"
    assert other["model_info"]["max_input_tokens"] == 32768 - 4096
    assert other["model_info"]["kloudllm_max_inflight"] == 256
    assert "kloudllm_openrouter_twin" not in other["model_info"]
    assert by_name["local/qwen3.8-27b"]["litellm_params"]["presence_penalty"] == 1.0


def test_an_unreachable_bare_endpoint_is_skipped_and_a_named_one_kept(tmp_path: Path) -> None:
    result, _ = _run_generator(
        tmp_path, with_vllm=False, with_openrouter=False,
        env_values={"VLLM_ENDPOINTS": "http://gone.test:8000,qwen3.8-flash=http://gone.test:8004"},
    )
    models, _ = _parse_dry_run(result.stdout)
    names = {m["model_name"] for m in models}
    assert "local/qwen3.8-flash" in names
    assert "gone.test:8000" in result.stderr


def test_the_node_endpoints_register(tmp_path: Path) -> None:
    result, _ = _run_generator(
        tmp_path, with_vllm=False, with_openrouter=False,
        env_values={"NODE_ENDPOINTS": "qwen3.8-27b=http://qwen.test:8000,bge-m3=http://bge.test:8000"},
    )
    models, _ = _parse_dry_run(result.stdout)
    by_name = {m["model_name"]: m for m in models}
    assert by_name["local/qwen3.8-27b"]["model_info"]["max_input_tokens"] == 65536 - 4096
    assert by_name["local/bge-m3"]["model_info"]["mode"] == "embedding"


def _exclude_catalogue(tmp_path: Path) -> Path:
    catalogue = tmp_path / "catalogue.json"
    catalogue.write_text(json.dumps({"data": [
        {"id": slug, "pricing": {"prompt": "0", "completion": "0"},
         "architecture": {"output_modalities": ["text"]}}
        for slug in (
            "liquid/lfm-2.5:free", "recursive/some-model:free",
            "thinkingmachines/tm-1:free", "other/keep-me:free",
        )
    ]}))
    return catalogue


def _registered_names(
    tmp_path: Path, exclude: str | None, allow: str = "*"
) -> tuple[set[str], str]:
    env_values = {"OR_PROVIDER_ALLOW": allow}
    if exclude is not None:
        env_values["OR_MODEL_EXCLUDE"] = exclude
    result, _ = _run_generator(
        tmp_path, with_vllm=False, with_openrouter=True, env_values=env_values,
        extra_env={"KLOUDLLM_FAKE_OR_CATALOGUE": str(_exclude_catalogue(tmp_path))},
    )
    models, _ = _parse_dry_run(result.stdout)
    return {m["model_name"] for m in models}, result.stderr


def test_no_model_exclusion_changes_nothing(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    base, _ = _registered_names(tmp_path / "a", None)
    empty, err = _registered_names(tmp_path / "b", "")
    assert base == empty
    assert "OR_MODEL_EXCLUDE" not in err
    assert {"tencent/hy4-preview", "liquid/lfm-2.5:free", "other/keep-me:free"} <= base


@pytest.mark.parametrize(
    ("spec", "gone", "kept"),
    [
        # provider/ prefix
        ("tencent/", {"tencent/hy4-preview"}, {"liquid/lfm-2.5:free", "deepseek/"}),
        ("tencent/*,openai/gpt-6-luna", {"tencent/hy4-preview", "openai/gpt-6-luna"}, {"openai/gpt-6.1-sol"}),
        # exact provider/model, commercial and free (with and without :free)
        ("tencent/hy4-preview", {"tencent/hy4-preview"}, {"liquid/lfm-2.5:free"}),
        ("liquid/lfm-2.5:free", {"liquid/lfm-2.5:free"}, {"tencent/hy4-preview"}),
        ("liquid/lfm-2.5", {"liquid/lfm-2.5:free"}, {"recursive/some-model:free"}),
        # glob, with spaces around the commas
        ("liquid/lfm-*:free , recursive/*", {"liquid/lfm-2.5:free", "recursive/some-model:free"},
         {"thinkingmachines/tm-1:free", "other/keep-me:free"}),
        (
            "tencent/*,liquid/*,recursive/*,thinkingmachines/*",
            {"tencent/hy4-preview", "liquid/lfm-2.5:free", "recursive/some-model:free",
             "thinkingmachines/tm-1:free"},
            {"other/keep-me:free"},
        ),
    ],
)
def test_excluded_openrouter_models_are_not_registered(
    tmp_path: Path, spec: str, gone: set[str], kept: set[str]
) -> None:
    names, err = _registered_names(tmp_path, spec)
    assert not (gone & names)
    assert all(any(n.startswith(k) or n == k for n in names) for k in kept)
    assert "OR_MODEL_EXCLUDE left out" in err
    for slug in gone:
        assert slug in err


def test_only_the_allowed_providers_register_by_default(tmp_path: Path) -> None:
    result, _ = _run_generator(
        tmp_path, with_vllm=True, with_openrouter=True,
        extra_env={"KLOUDLLM_FAKE_OR_CATALOGUE": str(_exclude_catalogue(tmp_path))},
    )
    models, _ = _parse_dry_run(result.stdout)
    names = {m["model_name"] for m in models}
    providers = {n.split("/")[0] for n in names}
    assert providers <= {
        "qwen", "deepseek", "anthropic", "google", "moonshotai", "nvidia", "openai",
        "perplexity", "x-ai", "z-ai", "bytedance-seed", "meta-llama", "mistralai", "local",
    }
    assert {"nvidia/nemotron-3.5-super-vl", "anthropic/claude-fable-5.2",
            "bytedance-seed/seedream-5-0-flash", "local/qwen3.8-27b"} <= names
    assert not any(n.startswith(("tencent/", "xiaomi/", "minimax/", "recraft/",
                                 "liquid/", "recursive/", "thinkingmachines/"))
                   for n in names)
    assert "other/keep-me:free" not in names


def test_an_empty_provider_allowlist_means_the_default_not_no_limit(tmp_path: Path) -> None:
    names, _ = _registered_names(tmp_path, None, allow="")
    assert "tencent/hy4-preview" not in names
    assert "openai/gpt-6.1-sol" in names


def test_a_provider_can_be_allowed_again(tmp_path: Path) -> None:
    names, _ = _registered_names(
        tmp_path, None, allow="openai,tencent,liquid")
    assert "tencent/hy4-preview" in names and "liquid/lfm-2.5:free" in names
    assert "deepseek/deepseek-v4.1-flash" not in names


def test_excluding_free_models_keeps_the_paid_twin(tmp_path: Path) -> None:
    catalogue = tmp_path / "catalogue.json"
    catalogue.write_text(json.dumps({"data": [
        {"id": "google/gemma-4-31b-it", "pricing": {"prompt": "0.0000002", "completion": "0.0000004"},
         "architecture": {"output_modalities": ["text"]}},
        {"id": "google/gemma-4-31b-it:free", "pricing": {"prompt": "0", "completion": "0"},
         "architecture": {"output_modalities": ["text"]}},
    ]}))
    result, _ = _run_generator(
        tmp_path, with_vllm=False, with_openrouter=True,
        env_values={"OR_MODEL_EXCLUDE": "*:free"},
        extra_env={"KLOUDLLM_FAKE_OR_CATALOGUE": str(catalogue)},
    )
    models, _ = _parse_dry_run(result.stdout)
    by_name = {m["model_name"]: m for m in models}
    assert "google/gemma-4-31b-it" in by_name
    assert "google/gemma-4-31b-it:free" not in by_name
    info = by_name["google/gemma-4-31b-it"]["model_info"]
    assert info["input_cost_per_token"] == pytest.approx(2e-7)
    assert info["output_cost_per_token"] == pytest.approx(4e-7)


def test_open_models_register_with_catalogue_capabilities(tmp_path: Path) -> None:
    def entry(slug, ctx, inp, tools, free=False):
        price = "0" if free else "0.0000001"
        return {"id": slug, "context_length": ctx,
                "pricing": {"prompt": price, "completion": price},
                "architecture": {"input_modalities": inp, "output_modalities": ["text"]},
                "supported_parameters": ["tools"] if tools else []}
    catalogue = tmp_path / "catalogue.json"
    catalogue.write_text(json.dumps({"data": [
        entry("meta-llama/llama-4-scout", 1310720, ["text", "image"], True),
        entry("meta-llama/llama-4-scout:free", 131072, ["text"], True, True),
        entry("google/gemma-3-4b-it", 131072, ["text", "image"], False),
        entry("google/gemma-3-4b-it:free", 131072, ["text"], False, True),
        entry("openai/gpt-oss-120b", 131072, ["text"], True),
        entry("openai/gpt-oss-120b:free", 131072, ["text"], True, True),
        entry("typesafe/jev-router", 1000, ["text"], True),
    ]}))
    result, _ = _run_generator(
        tmp_path, with_vllm=False, with_openrouter=True,
        env_values={"OR_PROVIDER_ALLOW": "", "OR_MODEL_EXCLUDE": "*:free"},
        extra_env={"KLOUDLLM_FAKE_OR_CATALOGUE": str(catalogue)},
    )
    models, _ = _parse_dry_run(result.stdout)
    by_name = {m["model_name"]: m["model_info"] for m in models}
    for slug in ("meta-llama/llama-3.3-70b-instruct", "meta-llama/llama-4-maverick",
                 "meta-llama/llama-4-scout", "google/gemma-4-26b-a4b-it",
                 "google/gemma-3-27b-it", "google/gemma-3-12b-it", "google/gemma-3-4b-it",
                 "openai/gpt-oss-120b", "openai/gpt-oss-20b"):
        assert slug in by_name, slug
    assert not any(n.endswith(":free") for n in by_name)
    assert not any(n.startswith("typesafe/") for n in by_name)
    scout = by_name["meta-llama/llama-4-scout"]
    assert scout["max_input_tokens"] == 1310720 and scout["supports_vision"] is True
    assert "supports_function_calling" not in scout
    assert by_name["google/gemma-3-4b-it"]["supports_function_calling"] is False
    assert "supports_vision" not in by_name["openai/gpt-oss-120b"]


def test_mistral_qwen_and_kimi_models_register_without_free_variants(tmp_path: Path) -> None:
    def entry(slug, inp, free=False):
        price = "0" if free else "0.0000001"
        return {"id": slug, "context_length": 262144,
                "pricing": {"prompt": price, "completion": price},
                "architecture": {"input_modalities": inp, "output_modalities": ["text"]},
                "supported_parameters": ["tools"]}
    catalogue = tmp_path / "catalogue.json"
    catalogue.write_text(json.dumps({"data": [
        entry("mistralai/mistral-nemo", ["text"]),
        entry("mistralai/mistral-nemo:free", ["text"], True),
        entry("moonshotai/kimi-k3", ["text", "image"]),
        entry("typesafe/jev-1.14", ["text"]),
    ]}))
    result, _ = _run_generator(
        tmp_path, with_vllm=False, with_openrouter=True,
        env_values={"OR_PROVIDER_ALLOW": "", "OR_MODEL_EXCLUDE": "*:free"},
        extra_env={"KLOUDLLM_FAKE_OR_CATALOGUE": str(catalogue)},
    )
    models, _ = _parse_dry_run(result.stdout)
    by_name = {m["model_name"]: m["model_info"] for m in models}
    for slug in (
        "mistralai/mistral-large-4-0", "mistralai/mistral-medium-3-5",
        "mistralai/mistral-small-2603", "mistralai/ministral-14b-2512",
        "mistralai/ministral-8b-2512", "mistralai/ministral-3b-2512",
        "mistralai/codestral-2508", "mistralai/devstral-2512", "mistralai/mistral-nemo",
        "qwen/qwen3.6-35b-a3b", "qwen/qwen3.5-9b",
        "qwen/qwen3.5-35b-a3b", "qwen/qwen3-vl-235b-a22b-instruct",
        "moonshotai/kimi-k3", "moonshotai/kimi-k3.1-pro",
    ):
        assert slug in by_name, slug
    assert "mistralai/mistral-nemo:free" not in by_name
    assert not any(n.startswith("typesafe/") for n in by_name)
    assert not any("voxtral" in n for n in by_name)  # recordings stay local
    assert by_name["moonshotai/kimi-k3"]["supports_vision"] is True


def test_excluded_models_leave_the_team_allowlist(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("OPENROUTER_API_KEY=k\nOR_PROVIDER_ALLOW=*\nOR_MODEL_EXCLUDE=tencent/*\n")
    out = subprocess.run(
        [BASH, "-c", f'source "{ROOT}/scripts/lib.sh"; litellm_chat_models_csv'],
        env={**os.environ, "KLOUDLLM_ENV_FILE": str(env), "ENV_FILE": str(env)},
        cwd=ROOT, text=True, capture_output=True, check=False,
    )
    assert out.returncode == 0, out.stderr
    assert "tencent/" not in out.stdout
    assert "deepseek/" in out.stdout


def test_every_env_the_generator_references_reaches_the_container() -> None:
    """`os.environ/X` in generated config must be passed to the LiteLLM service by compose."""
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    passed = set((compose["services"]["litellm"].get("environment") or {}).keys())
    referenced = set(re.findall(r"os\.environ/([A-Z0-9_]+)", GENERATOR.read_text()))
    missing = referenced - passed
    assert not missing, f"docker-compose.yml does not pass {sorted(missing)} to litellm"


def test_one_model_served_under_two_names_keeps_every_replica(tmp_path: Path) -> None:
    """Each server registers under its own served name, so no replica is dropped."""
    result, _ = _run_generator(
        tmp_path,
        with_vllm=False,
        with_openrouter=False,
        env_values={"VLLM_ENDPOINTS": "http://bge.test:8000,http://bge2.test:8000"},
    )
    models, _ = _parse_dry_run(result.stdout)
    served = sorted(
        m["litellm_params"]["model"] for m in models if m["model_name"] == "local/bge-m3"
    )
    assert served == ["hosted_vllm/BAAI/bge-m3", "hosted_vllm/local/bge-m3"]


@pytest.mark.parametrize(
    ("labels", "expected"),
    [
        ('block_size="16",cache_dtype="fp8",mamba_cache_dtype="auto",mamba_ssm_cache_dtype="float32"', "fp8"),
        ('mamba_ssm_cache_dtype="float32",mamba_cache_dtype="auto",cache_dtype="fp8",engine="0"', "fp8"),
        ('cache_dtype="fp8",mamba_cache_dtype="auto"', "fp8"),
        ('cache_dtype="auto",mamba_cache_dtype="auto",mamba_ssm_cache_dtype="float32"', ""),
        ('mamba_ssm_cache_dtype="float32",cache_dtype="auto"', ""),
        ('mamba_ssm_cache_dtype="float32"', ""),
    ],
)
def test_the_kv_cache_label_is_exactly_cache_dtype(tmp_path: Path, labels: str, expected: str) -> None:
    _require_associative_array_bash()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    curl = bin_dir / "curl"
    curl.write_text(
        '#!/bin/sh\nprintf \'%s\\n\' "vllm:cache_config_info{$KLOUDLLM_LABELS} 1.0"\n'
    )
    curl.chmod(curl.stat().st_mode | stat.S_IXUSR)
    out = subprocess.run(
        [BASH, "-c", f'source "{ROOT}/scripts/lib.sh"; vllm_discover_kv_cache http://x.test:8000'],
        env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "KLOUDLLM_LABELS": labels,
             "KLOUDLLM_ENV_FILE": str(tmp_path / "none")},
        cwd=ROOT, text=True, capture_output=True, check=False,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == expected
