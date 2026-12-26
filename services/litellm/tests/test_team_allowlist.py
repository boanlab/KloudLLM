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


def _run_manage(tmp_path: Path, *args: str) -> tuple[subprocess.CompletedProcess[str], list[dict]]:
    version = subprocess.run(
        [BASH, "-c", 'printf "%s" "${BASH_VERSINFO[0]}"'],
        text=True, capture_output=True, check=False,
    )
    if version.returncode != 0 or int(version.stdout or "0") < 4:
        pytest.skip("manage.sh targets Linux and requires Bash 4+")

    env_file = tmp_path / ".env"
    env_file.write_text(
        "LITELLM_MASTER_KEY=test-master-key\n"
        "NODE_ENDPOINTS=qwen3.8-27b=http://qwen.test:8000,bge-m3=http://bge.test:8003\n"
        "OPENROUTER_API_KEY=\n"
    )
    capture = tmp_path / "calls.jsonl"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    curl = bin_dir / "curl"
    curl.write_text(textwrap.dedent("""\
        #!/bin/sh
        url=""; payload=""; previous=""
        for arg in "$@"; do
          if [ "$previous" = "-d" ]; then payload="$arg"; fi
          case "$arg" in http://*|https://*) url="$arg" ;; esac
          previous="$arg"
        done
        case "$url" in
          */team/list)
            printf '%s\\n' '[{"team_id":"restricted","team_alias":"restricted","models":["openai/gpt"]},{"team_id":"app","team_alias":"app-other","models":[]}]' ;;
          */team/new|*/team/update|*/key/generate|*/user/new)
            printf '{"path":"%s","body":%s}\\n' "${url##*/}" "$(printf '%s' "$payload" | tr -d '\\n')" >> "$KLOUDLLM_TEST_CAPTURE"
            case "$url" in
              */team/new) printf '%s\\n' '{"team_id":"t-1"}' ;;
              */key/generate) printf '%s\\n' '{"key":"sk-app-1"}' ;;
              *) printf '%s\\n' '{}' ;;
            esac ;;
          *) printf '%s\\n' '{}' ;;
        esac
        printf '%s\\n' '200'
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
    })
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


def test_team_sync_leaves_unrestricted_teams_alone_and_lists_every_kind(tmp_path: Path) -> None:
    result, calls = _run_manage(tmp_path, "team", "sync")
    assert result.returncode == 0, result.stderr
    assert [c["body"]["team_id"] for c in calls] == ["restricted"]
    models = calls[0]["body"]["models"]
    assert "local/qwen3.8-27b" in models and "local/bge-m3" in models


def test_an_admin_app_key_is_owned_by_a_proxy_admin_user(tmp_path: Path) -> None:
    result, calls = _run_manage(tmp_path, "app", "create", "--name", "kloudchat", "--admin")
    assert result.returncode == 0, result.stderr
    assert [c["path"] for c in calls] == ["new", "new", "generate"]
    assert calls[1]["body"] == {"user_id": "app-kloudchat", "user_role": "proxy_admin"}
    assert calls[2]["body"]["user_id"] == "app-kloudchat"
    assert calls[2]["body"]["team_id"] == "t-1"
