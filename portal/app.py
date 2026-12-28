"""KloudLLM portal: model list, live state, API examples, coding-agent setup.

Read-only and keyless: models from LiteLLM's config file, state from metrics-shim.
"""

from __future__ import annotations

import os
from pathlib import Path

from catalog import KINDS, Catalog
from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from snippets import KEY_ENV, agent_guides, model_examples
from status import Poller

HERE = Path(__file__).parent
PREFIX = "/portal"

CATALOG = Catalog(
    os.getenv("PORTAL_LITELLM_CONFIG", "/config/litellm/config.yaml"),
    os.getenv("PORTAL_MODEL_CATALOG", "/config/kloudllm/models.yaml"),
)
POLLER = Poller(
    os.getenv("PORTAL_METRICS_URL", "http://metrics-shim:9200"),
    os.getenv("PORTAL_LITELLM_URL", "http://litellm:8000"),
    ttl=float(os.getenv("PORTAL_STATUS_TTL", "5")),
)
#: Gateway origin for examples; request origin when unset
PUBLIC_URL = os.getenv("PORTAL_PUBLIC_URL", "").rstrip("/")
#: Key contact
KEY_CONTACT = os.getenv("PORTAL_KEY_CONTACT") or "KloudLLM 운영자"
SITE_NAME = os.getenv("PORTAL_TITLE") or "KloudLLM"

templates = Jinja2Templates(directory=HERE / "templates")
app = FastAPI(title="KloudLLM Portal", docs_url=None, redoc_url=None, openapi_url=None)
router = APIRouter(prefix=PREFIX)


def base_url(request: Request) -> str:
    if PUBLIC_URL:
        return PUBLIC_URL
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc
    return f"{proto}://{host}"


def _page(request: Request, template: str, active: str, status_code: int = 200, **context) -> HTMLResponse:
    return templates.TemplateResponse(request, template, {
        "prefix": PREFIX, "active": active, "base": base_url(request),
        "key_env": KEY_ENV, "key_contact": KEY_CONTACT, "site": SITE_NAME, **context,
    }, status_code=status_code)


def _default_chat(models) -> tuple[str, str, int | None]:
    """Agent-guide defaults (main, small, context): the largest-context local chat model."""
    chats = [m for m in models if m.kind == "chat" and m.tools] or [m for m in models if m.kind == "chat"]
    local = [m for m in chats if m.local] or chats
    if not local:
        return "local/<모델>", "local/<모델>", None
    main = max(local, key=lambda m: m.context or 0)
    small = min(local, key=lambda m: m.context or 0) if len(local) > 1 else main
    return main.name, small.name, main.context


@router.get("/", response_class=HTMLResponse)
async def models_page(request: Request):
    models = CATALOG.models()
    kinds = [(k, KINDS[k][0]) for k in KINDS if any(m.kind == k for m in models)]
    providers = sorted({m.provider for m in models if not m.local})
    return _page(request, "models.html", "models", models=models, kinds=kinds, providers=providers)


@router.get("/models/{name:path}", response_class=HTMLResponse)
async def model_page(request: Request, name: str):
    model = CATALOG.get(name)
    if model is None:
        return _page(request, "missing.html", "models", status_code=404, name=name)
    base = base_url(request)
    twin = CATALOG.get(model.twin) if model.twin else None
    return _page(request, "model.html", "models", model=model, twin=twin,
                 examples=model_examples(model, base))


@router.get("/status", response_class=HTMLResponse)
async def status_page(request: Request):
    return _page(request, "status.html", "status")


@router.get("/agents", response_class=HTMLResponse)
async def agents_page(request: Request, model: str = "", small: str = ""):
    models = CATALOG.models()
    main, light, ctx = _default_chat(models)
    chats = [m for m in models if m.kind == "chat"]
    picked = next((m for m in chats if m.name == model), None)
    if picked:
        main, ctx = picked.name, picked.context
    picked_small = next((m for m in chats if m.name == small), None)
    if picked_small:
        light = picked_small.name
    elif picked:
        light = picked.name
    return _page(request, "agents.html", "agents", guides=agent_guides(base_url(request), main, light, ctx),
                 chats=chats, main=main, small=light)


@router.get("/api", response_class=HTMLResponse)
async def api_page(request: Request):
    models = CATALOG.models()
    main, _, _ = _default_chat(models)
    picked = CATALOG.get(main)
    twin = picked.twin if picked and picked.twin and CATALOG.get(picked.twin) else None
    return _page(request, "api.html", "api", kinds=KINDS, example_model=main, example_twin=twin)


@router.get("/api/models")
async def api_models():
    return {"models": [m.public() for m in CATALOG.models()]}


@router.get("/api/status")
async def api_status():
    snap = await POLLER.snapshot(CATALOG.models())
    return JSONResponse(snap.public(), headers={"Cache-Control": "no-store"})


@router.get("/health")
async def health():
    return {"status": "ok", "models": len(CATALOG.models())}


@app.get("/")
async def root():
    return RedirectResponse(f"{PREFIX}/")


@app.get(PREFIX)
async def bare_prefix():
    return RedirectResponse(f"{PREFIX}/")


app.include_router(router)
app.mount(f"{PREFIX}/static", StaticFiles(directory=HERE / "static"), name="static")
