"""Copy-ready examples per model and coding agent; ``base`` excludes ``/v1``."""

from __future__ import annotations

import json

from catalog import Model

KEY_ENV = "KLOUDLLM_API_KEY"


def _json(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=False)


def _py_json(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=4).replace("true", "True").replace("false", "False")


def model_examples(model: Model, base: str) -> list[tuple[str, str, str]]:
    """(tab label, language, code) for one model."""
    v1 = f"{base}/v1"
    name = model.name
    auth = f'-H "Authorization: Bearer ${KEY_ENV}"'
    kind = model.kind
    if model.route == "/v1/chat/completions":
        body: dict = {"model": name, "messages": [{"role": "user", "content": "안녕하세요"}]}
        if kind == "image":
            body = {"model": name, "modalities": ["image", "text"],
                    "messages": [{"role": "user", "content": "노을 지는 바다 그림"}]}
        elif kind == "audio":
            body = {"model": name, "modalities": ["text", "audio"],
                    "audio": {"voice": "alloy", "format": "wav"},
                    "messages": [{"role": "user", "content": "짧은 인사말을 읽어 줘"}]}
        curl = (f"curl {v1}/chat/completions \\\n  {auth} \\\n  -H 'Content-Type: application/json' \\\n"
                f"  -d '{_json(body)}'")
        extra = ""
        if kind == "image":
            extra = '\n# 이미지는 choices[0].message.images[].image_url.url (data: URL)'
        elif kind == "audio":
            extra = '\n# 오디오는 choices[0].message.audio.data (base64)'
        py_kwargs = "".join(f",\n    {k}={_py_json(v) if not isinstance(v, str) else repr(v)}"
                            for k, v in body.items() if k not in ("model", "messages"))
        python = f"""from openai import OpenAI
import os

client = OpenAI(base_url="{v1}", api_key=os.environ["{KEY_ENV}"])
resp = client.chat.completions.create(
    model="{name}",
    messages=[{{"role": "user", "content": {json.dumps(body["messages"][0]["content"], ensure_ascii=False)}}}]{py_kwargs},
)
print(resp.choices[0].message.content){extra}"""
        stream = f"""from openai import OpenAI
import os

client = OpenAI(base_url="{v1}", api_key=os.environ["{KEY_ENV}"])
stream = client.chat.completions.create(
    model="{name}",
    messages=[{{"role": "user", "content": "한 문단으로 자기소개 해 줘"}}],
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)"""
        js = f"""import OpenAI from "openai";

const client = new OpenAI({{ baseURL: "{v1}", apiKey: process.env.{KEY_ENV} }});
const resp = await client.chat.completions.create({{
  model: "{name}",
  messages: [{{ role: "user", content: "안녕하세요" }}],
}});
console.log(resp.choices[0].message.content);"""
        tabs = [("curl", "bash", curl), ("Python", "python", python)]
        if kind == "chat":
            tabs.append(("Python 스트리밍", "python", stream))
            tabs.append(("JavaScript", "javascript", js))
        return tabs
    if kind == "embedding":
        return [
            ("curl", "bash", f"curl {v1}/embeddings \\\n  {auth} \\\n  -H 'Content-Type: application/json' \\\n"
                             f"  -d '{_json({'model': name, 'input': ['첫 문장', '두 번째 문장']})}'"),
            ("Python", "python", f"""from openai import OpenAI
import os

client = OpenAI(base_url="{v1}", api_key=os.environ["{KEY_ENV}"])
resp = client.embeddings.create(model="{name}", input=["첫 문장", "두 번째 문장"])
print(len(resp.data[0].embedding))"""),
        ]
    if kind == "rerank":
        body = {"model": name, "query": "GPU 메모리 계산", "documents": ["KV 캐시 크기 계산법", "점심 메뉴 추천"], "top_n": 2}
        return [
            ("curl", "bash", f"curl {v1}/rerank \\\n  {auth} \\\n  -H 'Content-Type: application/json' \\\n"
                             f"  -d '{_json(body)}'"),
            ("Python", "python", f"""import os, httpx

resp = httpx.post(
    "{v1}/rerank",
    headers={{"Authorization": f"Bearer {{os.environ['{KEY_ENV}']}}"}},
    json={_py_json(body)},
)
for r in resp.json()["results"]:
    print(r["index"], r["relevance_score"])"""),
        ]
    if kind == "stt":
        return [
            ("curl", "bash", f"curl {v1}/audio/transcriptions \\\n  {auth} \\\n  -F model={name} \\\n  -F file=@talk.wav"),
            ("Python", "python", f"""from openai import OpenAI
import os

client = OpenAI(base_url="{v1}", api_key=os.environ["{KEY_ENV}"])
with open("talk.wav", "rb") as f:
    text = client.audio.transcriptions.create(model="{name}", file=f)
print(text.text)"""),
        ]
    if kind == "tts":
        def curl(body: dict) -> tuple[str, str, str]:
            return ("curl", "bash", f"curl {v1}/audio/speech \\\n  {auth} \\\n"
                    f"  -H 'Content-Type: application/json' \\\n"
                    f"  -d '{_json(body)}' \\\n  --output out.wav")

        if not model.local:
            # OpenRouter: model's default voice
            body = {"model": name, "input": "안녕하세요. 반갑습니다.", "response_format": "wav"}
            return [curl(body), ("Python", "python", f"""import os, httpx

resp = httpx.post(
    "{v1}/audio/speech",
    headers={{"Authorization": f"Bearer {{os.environ['{KEY_ENV}']}}"}},
    json={_py_json(body)},
    timeout=120,
)
resp.raise_for_status()
open("out.wav", "wb").write(resp.content)""")]
        body = {"model": name, "input": "안녕하세요. 반갑습니다.", "voice": "sohee", "response_format": "wav"}
        return [curl(body), ("Python", "python", f"""from openai import OpenAI
import os

client = OpenAI(base_url="{v1}", api_key=os.environ["{KEY_ENV}"])
audio = client.audio.speech.create(
    model="{name}", input="안녕하세요. 반갑습니다.", voice="sohee", response_format="wav",
)
audio.write_to_file("out.wav")
# Content-Type 헤더는 항상 audio/mpeg 로 오니 response_format 을 따른다""")]
    if kind == "image":
        body = {"model": name, "prompt": "노을 지는 바다, 수채화", "size": "1024x1024"}
        return [
            ("curl", "bash", f"curl {v1}/images/generations \\\n  {auth} \\\n  -H 'Content-Type: application/json' \\\n"
                             f"  -d '{_json(body)}' \\\n  | jq -r '.data[0].b64_json' | base64 -d > out.png"),
            ("Python", "python", f"""from openai import OpenAI
import base64, os

client = OpenAI(base_url="{v1}", api_key=os.environ["{KEY_ENV}"])
img = client.images.generate(model="{name}", prompt="노을 지는 바다, 수채화", size="1024x1024")
open("out.png", "wb").write(base64.b64decode(img.data[0].b64_json))"""),
        ]
    if kind == "image-edit":
        return [
            ("curl", "bash", f"curl {v1}/images/edits \\\n  {auth} \\\n  -F model={name} \\\n"
                             f"  -F image=@input.png \\\n  -F prompt='배경을 밤하늘로 바꿔 줘' \\\n"
                             f"  | jq -r '.data[0].b64_json' | base64 -d > out.png"),
            ("Python", "python", f"""from openai import OpenAI
import base64, os

client = OpenAI(base_url="{v1}", api_key=os.environ["{KEY_ENV}"])
with open("input.png", "rb") as f:
    img = client.images.edit(model="{name}", image=f, prompt="배경을 밤하늘로 바꿔 줘")
open("out.png", "wb").write(base64.b64decode(img.data[0].b64_json))"""),
        ]
    return []


def agent_guides(base: str, model: str, small: str, context: int | None) -> list[dict]:
    """Coding-agent setup for main and small models."""
    v1 = f"{base}/v1"
    ctx = context or 131072
    claude_env = {
        "ANTHROPIC_BASE_URL": base,
        # Claude Code assumes 1M for unknown models
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(ctx),
        "ANTHROPIC_AUTH_TOKEN": "<발급받은 키>",
        "ANTHROPIC_MODEL": model,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
        "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": small,
        "CLAUDE_CODE_SUBAGENT_MODEL": model,
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
    }
    return [
        {
            "id": "claude-code",
            "name": "Claude Code",
            "intro": "ANTHROPIC_BASE_URL 에는 /v1 을 붙이지 않는다.",
            "steps": [
                ("~/.claude/settings.json", "json",
                 json.dumps({"env": claude_env}, indent=2, ensure_ascii=False)),
                ("또는 셸에서", "bash",
                 "\n".join(f"export {k}={v if k != 'ANTHROPIC_AUTH_TOKEN' else '$' + KEY_ENV}"
                           for k, v in claude_env.items()) + "\nclaude"),
                ("연결 확인", "bash",
                 f"curl -sS {base}/v1/messages \\\n  -H \"Authorization: Bearer ${KEY_ENV}\" \\\n"
                 f"  -H 'anthropic-version: 2023-06-01' -H 'content-type: application/json' \\\n"
                 f"  -d '{_json({'model': model, 'max_tokens': 16, 'messages': [{'role': 'user', 'content': '안녕'}]})}'"),
            ],
            "notes": [
                "Claude Code 안에서 /status 를 입력해 base URL 이 이 주소인지 확인한다.",
                "Claude 외 모델은 공식 지원 대상이 아니라 품질이 모델마다 다르다.",
            ],
        },
        {
            "id": "codex",
            "name": "Codex CLI",
            "intro": "Responses API(/v1/responses)를 쓴다.",
            "steps": [
                ("~/.codex/config.toml", "toml",
                 f'model = "{model}"\nmodel_provider = "kloudllm"\nmodel_context_window = {ctx}\n\n'
                 f'[model_providers.kloudllm]\nname = "KloudLLM"\nbase_url = "{v1}"\n'
                 f'env_key = "{KEY_ENV}"\nwire_api = "responses"'),
                ("실행", "bash", f"export {KEY_ENV}=<발급받은 키>\ncodex"),
            ],
            "notes": [
                "provider 이름에 openai, ollama 같은 예약어는 쓰지 않는다.",
            ],
        },
        {
            "id": "opencode",
            "name": "OpenCode",
            "intro": "OpenAI 호환 공급자로 등록한다.",
            "steps": [
                ("opencode.json", "json", json.dumps({
                    "$schema": "https://opencode.ai/config.json",
                    "model": f"kloudllm/{model}",
                    "providers": {"kloudllm": {
                        "name": "KloudLLM",
                        "env": [KEY_ENV],
                        "package": "@opencode/ai/providers/openai-compatible",
                        "settings": {"baseURL": v1},
                        "models": {model: {"name": model, "limit": {"context": ctx, "output": 8192}}},
                    }},
                }, indent=2, ensure_ascii=False)),
            ],
            "notes": [],
        },
        {
            "id": "aider",
            "name": "Aider",
            "intro": "OpenAI 호환 엔드포인트로 연결하고 모델 이름 앞에 openai/ 를 붙인다.",
            "steps": [
                ("실행", "bash",
                 f"export OPENAI_API_BASE={v1}\nexport OPENAI_API_KEY=${KEY_ENV}\naider --model openai/{model}"),
            ],
            "notes": [],
        },
        {
            "id": "continue",
            "name": "Continue (VS Code / JetBrains)",
            "intro": "config.yaml 에 OpenAI 호환 모델로 추가한다.",
            "steps": [
                ("~/.continue/config.yaml", "yaml",
                 f"name: KloudLLM\nversion: 0.0.1\nschema: v1\n\nmodels:\n  - name: {model}\n    provider: openai\n"
                 f"    model: {model}\n    apiBase: {v1}\n    apiKey: <발급받은 키>\n    roles:\n      - chat\n      - edit\n      - apply"),
            ],
            "notes": [],
        },
        {
            "id": "sdk",
            "name": "OpenAI 호환 도구 일반",
            "intro": "OpenAI SDK 를 쓰는 도구는 base URL 과 키만 바꾸면 된다.",
            "steps": [
                ("환경 변수", "bash", f"export OPENAI_BASE_URL={v1}\nexport OPENAI_API_KEY=${KEY_ENV}"),
            ],
            "notes": [],
        },
    ]
