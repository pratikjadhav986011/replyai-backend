from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.config import settings
from app.core.logging_middleware import log_requests

app = FastAPI(title="ReplyAI Backend", version="1.0.0")

# Request logging — so 4xx / crashes are visible in the terminal
app.middleware("http")(log_requests)

# CORS configuration
# ───────────────────
# Chrome MV3 content scripts fetch with the page's origin (e.g.
# `https://web.whatsapp.com`) — NOT the extension origin. We allow all origins
# because:
#   1. This is a local-only API (bound to your machine)
#   2. We don't use cookies/credentials (allow_credentials=False)
#   3. The future Telegram/Slack/etc adapters will fetch from many origins
#
# `allow_origins=["*"]` + `allow_credentials=False` is CORS-spec-compliant
# (the wildcard is rejected only when credentials=True).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    # Expose headers some clients use for streaming progress
    expose_headers=["*"],
    max_age=86400,  # cache preflight for 24h
)

app.include_router(router, prefix="/api")


@app.get("/")
async def root():
    return {"name": "ReplyAI Backend", "status": "ok"}


@app.get("/health")
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    print(f"\n→ ReplyAI backend starting on http://{settings.host}:{settings.port}")
    print(f"  Health:   http://127.0.0.1:{settings.port}/health")
    print(f"  Docs:     http://127.0.0.1:{settings.port}/docs\n")
    uvicorn.run("main:app", host=settings.host, port=settings.port, reload=True)
