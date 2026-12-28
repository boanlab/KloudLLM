from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
BASH = shutil.which("bash") or "bash"


def _run_manage(tmp_path: Path, *args: str, fail: str = "",
                ledger: dict[str, object] | None = None, config: str | None = None,
                env_extra: str = "", teams: list[dict] | None = None) -> tuple[subprocess.CompletedProcess[str], list[dict]]:
    version = subprocess.run(
        [BASH, "-c", 'printf "%s" "${BASH_VERSINFO[0]}"'],
        text=True, capture_output=True, check=False,
    )
    if version.returncode != 0 or int(version.stdout or "0") < 4:
        pytest.skip("manage.sh targets Linux and requires Bash 4+")

    env_file = tmp_path / ".env"
    # env_extra first: the first assignment of a key wins
    env_file.write_text(
        env_extra
        + "LITELLM_MASTER_KEY=test-master-key\n"
        "NODE_ENDPOINTS=qwen3.8-27b=http://qwen.test:8000,bge-m3=http://bge.test:8003\n"
        "OPENROUTER_API_KEY=\n"
    )
    capture = tmp_path / "calls.jsonl"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    curl = bin_dir / "curl"
    curl.write_text(textwrap.dedent("""\
        #!/bin/sh
        url=""; payload=""; previous=""; status=200
        for arg in "$@"; do
          if [ "$previous" = "--data-binary" ] && [ "$arg" = "@-" ]; then payload="$(cat)"; fi
          # a header file (the master key) must still be open when curl runs
          if [ "$previous" = "-H" ]; then
            case "$arg" in @-) ;; @*) [ -r "${arg#@}" ] || { echo "header file gone" >&2; exit 26; } ;; esac
          fi
          case "$arg" in http://*|https://*) url="$arg" ;; esac
          previous="$arg"
        done
        case "$url" in
          */team/list)
            [ -n "${KLOUDLLM_TEST_TEAMS:-}" ] && printf '%s\\n' "$KLOUDLLM_TEST_TEAMS" || printf '%s\\n' '[{"team_id":"restricted","team_alias":"restricted","models":["local/bge-m3","local/qwen3.8-flash","local/gone","openai/x","openai/gpt-oss-20b","meta-llama/x:free","openrouter/*","all-proxy-models"]},{"team_id":"current","team_alias":"current","models":["local/bge-m3"]},{"team_id":"noalias","team_alias":null,"models":["local/bge-m3","local/gone"]},{"team_id":"app","team_alias":"app-other","models":[]}]' ;;
          */team/info*)
            printf '%s\\n' '{"team_info":{"rpm_limit":9000,"tpm_limit":100}}' ;;
          */key/list*)
            printf '%s\\n' '{"keys":[{"key_alias":"app-kloudchat-key","token":"hash-old"}]}' ;;
          */team/new|*/team/update|*/team/delete|*/key/generate|*/key/update|*/key/delete|*/user/new|*/user/delete)
            printf '{"path":"%s","body":%s}\\n' "${url##*/}" "$(printf '%s' "$payload" | tr -d '\\n')" >> "$KLOUDLLM_TEST_CAPTURE"
            case "$url" in
              */team/new) printf '%s\\n' '{"team_id":"t-1"}' ;;
              */key/generate) printf '%s\\n' '{"key":"sk-app-1"}' ;;
              *) printf '%s\\n' '{}' ;;
            esac ;;
          *) printf '%s\\n' '{}' ;;
        esac
        [ "${url##*/}" = "$KLOUDLLM_TEST_FAIL" ] && status=500
        # as curl does with no server: no body, code 000, exit 7
        [ "$KLOUDLLM_TEST_FAIL" = unreachable ] && { printf '000'; exit 7; }
        printf '%s\\n' "$status"
        """))
    curl.chmod(curl.stat().st_mode | stat.S_IXUSR)

    env = os.environ.copy()
    env.update({
        "ENV_FILE": str(env_file),
        "KLOUDLLM_ENV_FILE": str(env_file),
        "LITELLM_URL": "http://litellm.test",
        "KLOUDLLM_TEST_CAPTURE": str(capture),
        "PATH": f"{bin_dir}:{env['PATH']}",
        "KLOUDLLM_LEDGER_DIR": str(tmp_path / "ledger"),
        "KLOUDLLM_TEST_FAIL": fail,
        "KLOUDLLM_LITELLM_CONFIG_FILE": str(tmp_path / "config.yaml"),
        "KLOUDLLM_TEST_TEAMS": json.dumps(teams) if teams is not None else "",
    })
    if config is not None:
        (tmp_path / "config.yaml").write_text(config)
    for name, content in (ledger or {}).items():
        (tmp_path / "ledger").mkdir(exist_ok=True)
        (tmp_path / "ledger" / name).write_text(json.dumps(content))
    result = subprocess.run(
        [BASH, str(ROOT / "scripts" / "manage.sh"), *args],
        cwd=ROOT, env=env, text=True, capture_output=True, check=False,
    )
    calls = [json.loads(line) for line in capture.read_text().splitlines()] if capture.exists() else []
    return result, calls


def test_an_app_gets_an_unrestricted_team_and_a_key_bound_to_it(tmp_path: Path) -> None:
    result, calls = _run_manage(tmp_path, "app", "create", "--name", "kloudchat", "--budget", "500")
    assert result.returncode == 0, result.stderr
    assert [c["path"] for c in calls] == ["new", "generate"]
    team = calls[0]["body"]
    assert team["team_alias"] == "app-kloudchat"
    assert team["models"] == []
    assert team["max_budget"] == 500 and team["budget_duration"] == "1mo"
    key = calls[1]["body"]
    assert key["team_id"] == "t-1" and key["key_alias"] == "app-kloudchat-key"
    assert "user_id" not in key
    assert "KEY: sk-app-1" in result.stdout


def test_team_sync_only_drops_models_that_left_the_catalogue(tmp_path: Path) -> None:
    result, calls = _run_manage(tmp_path, "team", "sync")
    assert result.returncode == 0, result.stderr
    # unrestricted and up-to-date teams untouched; nothing is ever added. A catalogue
    # model with no node now (qwen3.8-flash) stays, and so does an OpenRouter model
    # while there is no OpenRouter key to judge it by
    assert calls == [{"path": "update", "body": {
        "team_id": "restricted",
        "models": ["local/bge-m3", "local/qwen3.8-flash", "openai/x", "openai/gpt-oss-20b",
                   "meta-llama/x:free", "openrouter/*", "all-proxy-models"]}},
        # a team without an alias (made in the LiteLLM UI) is read all the same
        {"path": "update", "body": {"team_id": "noalias", "models": ["local/bge-m3"]}}]


def test_team_sync_keeps_local_models_while_a_bare_endpoint_is_listed(tmp_path: Path) -> None:
    # a bare-URL server's model names are known only while it answers
    result, calls = _run_manage(tmp_path, "team", "sync",
                                env_extra="VLLM_ENDPOINTS=http://down.test:8000\n")
    assert result.returncode == 0, result.stderr
    assert calls == []


def test_a_team_without_models_gets_every_model(tmp_path: Path) -> None:
    result, calls = _run_manage(tmp_path, "team", "create", "--alias", "lab")
    assert result.returncode == 0, result.stderr
    assert calls[0]["body"]["models"] == []


def test_an_admin_app_key_is_owned_by_a_proxy_admin_user(tmp_path: Path) -> None:
    result, calls = _run_manage(tmp_path, "app", "create", "--name", "kloudchat", "--admin")
    assert result.returncode == 0, result.stderr
    assert [c["path"] for c in calls] == ["new", "new", "generate"]
    assert calls[1]["body"] == {"user_id": "app-kloudchat", "user_role": "proxy_admin"}
    assert calls[2]["body"]["user_id"] == "app-kloudchat"
    assert calls[2]["body"]["team_id"] == "t-1"


ROTATE_TEAMS = [{"team_alias": "app-kloudchat", "team_id": "t-k", "models": []}]
ROTATE_LEDGER = {
    "keys.json": [
        {"user_id": "", "key_alias": "app-kloudchat-key", "team_id": "t-k", "key": "sk-old"},
        {"user_id": "u", "key_alias": "someone-else", "team_id": "t-x", "key": "sk-other"},
    ],
}


def _ledger(tmp_path: Path) -> list[dict]:
    return json.loads((tmp_path / "ledger" / "keys.json").read_text())


def test_a_rotated_key_leaves_the_ledger(tmp_path: Path) -> None:
    result, calls = _run_manage(tmp_path, "app", "rotate", "--name", "kloudchat", ledger=ROTATE_LEDGER, teams=ROTATE_TEAMS)
    assert result.returncode == 0, result.stderr
    assert [c["path"] for c in calls] == ["update", "generate", "delete"]
    assert calls[0]["body"]["key"] == "hash-old"
    assert calls[0]["body"]["key_alias"].startswith("app-kloudchat-key-retired-")
    assert calls[2]["body"] == {"keys": ["hash-old"]}
    assert [(e["key_alias"], e["key"]) for e in _ledger(tmp_path)] == [
        ("someone-else", "sk-other"), ("app-kloudchat-key", "sk-app-1")]


def test_an_unrevoked_old_key_stays_marked_retired(tmp_path: Path) -> None:
    result, _ = _run_manage(tmp_path, "app", "rotate", "--name", "kloudchat",
                            fail="delete", ledger=ROTATE_LEDGER, teams=ROTATE_TEAMS)
    assert result.returncode == 0, result.stderr
    assert "could not be revoked" in result.stderr
    assert [(e["key_alias"], e["key"]) for e in _ledger(tmp_path)] == [
        ("app-kloudchat-key-retired", "sk-old"), ("someone-else", "sk-other"),
        ("app-kloudchat-key", "sk-app-1")]


def test_a_failed_rotation_puts_the_old_key_back(tmp_path: Path) -> None:
    result, calls = _run_manage(tmp_path, "app", "rotate", "--name", "kloudchat",
                                fail="generate", ledger=ROTATE_LEDGER, teams=ROTATE_TEAMS)
    assert result.returncode == 1
    assert [c["path"] for c in calls] == ["update", "generate", "update"]
    assert calls[2]["body"] == {"key": "hash-old", "key_alias": "app-kloudchat-key"}
    assert [e["key"] for e in _ledger(tmp_path)] == ["sk-old", "sk-other"]


@pytest.mark.parametrize("models", [",", " , ,"])
def test_an_empty_team_model_list_is_refused(tmp_path: Path, models: str) -> None:
    result, calls = _run_manage(tmp_path, "team", "models", "--id", "t", "--models", models)
    assert result.returncode == 1 and calls == []


def test_team_models_all_lifts_the_list(tmp_path: Path) -> None:
    result, calls = _run_manage(tmp_path, "team", "models", "--id", "t", "--models", "all")
    assert result.returncode == 0, result.stderr
    assert calls == [{"path": "update", "body": {"team_id": "t", "models": []}}]


def test_team_models_trims_names(tmp_path: Path) -> None:
    result, calls = _run_manage(tmp_path, "team", "models", "--id", "t", "--models", "local/bge-m3, local/qwen3.8-27b")
    assert result.returncode == 0, result.stderr
    assert calls[-1]["body"]["models"] == ["local/bge-m3", "local/qwen3.8-27b"]


def test_an_app_key_carries_its_team_limits(tmp_path: Path) -> None:
    result, calls = _run_manage(tmp_path, "app", "create", "--name", "kloudchat")
    assert result.returncode == 0, result.stderr
    assert calls[-1]["body"]["rpm_limit"] == 9000 and calls[-1]["body"]["tpm_limit"] == 100


def test_a_team_limit_above_the_key_ceiling_is_capped(tmp_path: Path) -> None:
    config = "litellm_settings:\n  upperbound_key_generate_params:\n    rpm_limit: 5000\n    tpm_limit: 10000000\n"
    result, calls = _run_manage(tmp_path, "app", "create", "--name", "kloudchat", config=config)
    assert result.returncode == 0, result.stderr
    assert calls[-1]["body"]["rpm_limit"] == 5000 and calls[-1]["body"]["tpm_limit"] == 100
    assert "key capped at the key ceiling (rpm_limit 9000 > ceiling 5000)" in result.stderr


def test_team_sync_keeps_an_openrouter_model_excluded_for_now(tmp_path: Path) -> None:
    # OR_MODEL_EXCLUDE (or a run policy) can lift; a named model stays on the team
    result, calls = _run_manage(tmp_path, "team", "sync",
                                env_extra="OPENROUTER_API_KEY=k\nOR_MODEL_EXCLUDE=openai/*\n")
    assert result.returncode == 0, result.stderr
    assert calls == [{"path": "update", "body": {
        "team_id": "restricted",
        "models": ["local/bge-m3", "local/qwen3.8-flash", "openai/gpt-oss-20b",
                   "meta-llama/x:free", "openrouter/*", "all-proxy-models"]}},
        {"path": "update", "body": {"team_id": "noalias", "models": ["local/bge-m3"]}}]


@pytest.mark.parametrize("args, rpm, tpm", [
    ((), 500, 1000000),
    (("--rpm", "50", "--tpm", "9000"), 50, 9000),
])
def test_a_service_key_has_its_own_rate_limits(tmp_path: Path, args: tuple[str, ...], rpm: int, tpm: int) -> None:
    # the key ceiling is sized for app keys; a service key does not inherit it
    result, calls = _run_manage(tmp_path, "key", "issue", "--service", "crawler", *args)
    assert result.returncode == 0, result.stderr
    assert calls[-1]["body"]["rpm_limit"] == rpm and calls[-1]["body"]["tpm_limit"] == tpm


def test_a_user_key_without_team_is_issued_outside_any_team(tmp_path: Path) -> None:
    result, calls = _run_manage(tmp_path, "key", "issue", "--user", "alice@example.com")
    assert result.returncode == 0, result.stderr
    (generate,) = calls
    assert "team_id" not in generate["body"] and generate["body"]["user_id"] == "alice@example.com"


def test_app_delete_revokes_the_keys_and_removes_the_team(tmp_path: Path) -> None:
    ledger = {"keys.json": [{"key_alias": "app-other-key", "key": "sk-a"},
                            {"key_alias": "app-other-key-retired", "key": "sk-b"},
                            {"key_alias": "app-other-keyring-key", "key": "sk-c"}]}
    result, calls = _run_manage(tmp_path, "app", "delete", "--name", "other", "--yes", ledger=ledger)
    assert result.returncode == 0, result.stderr
    assert [c["path"] for c in calls] == ["delete", "delete"]
    assert calls[0]["body"] == {"keys": ["hash-old"]} and calls[1]["body"] == {"team_ids": ["app"]}
    left = json.loads((tmp_path / "ledger" / "keys.json").read_text())
    assert [e["key_alias"] for e in left] == ["app-other-keyring-key"]  # another app's key stays


def test_app_delete_asks_first(tmp_path: Path) -> None:
    result, calls = _run_manage(tmp_path, "app", "delete", "--name", "other")
    assert result.returncode != 0 and calls == [] and "nothing deleted" in result.stdout


def test_an_unreachable_gateway_says_so(tmp_path: Path) -> None:
    for i, args in enumerate((("app", "list"), ("app", "rotate", "--name", "kloudchat"), ("team", "list"))):
        (tmp_path / str(i)).mkdir()
        result, calls = _run_manage(tmp_path / str(i), *args, fail="unreachable")
        assert result.returncode != 0 and calls == []
        assert "cannot reach LiteLLM" in result.stderr, args
        assert "no such app" not in result.stderr


def test_help_prints_the_usage(tmp_path: Path) -> None:
    result, _ = _run_manage(tmp_path, "app", "create", "--help")
    assert result.returncode == 0 and "app    create" in result.stdout


def test_revoking_by_token_hash_also_clears_the_ledger(tmp_path: Path) -> None:
    import hashlib
    ledger = {"keys.json": [{"key_alias": "alice-key", "key": "sk-alice"},
                            {"key_alias": "bob-key", "key": "sk-bob"}]}
    digest = hashlib.sha256(b"sk-alice").hexdigest()  # LiteLLM's token hash
    result, calls = _run_manage(tmp_path, "key", "revoke", "--key", digest, ledger=ledger)
    assert result.returncode == 0, result.stderr
    assert calls == [{"path": "delete", "body": {"keys": [digest]}}]
    assert [e["key_alias"] for e in _ledger(tmp_path)] == ["bob-key"]
