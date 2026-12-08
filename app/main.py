from pathlib import Path
import structlog
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.config import get_settings
from app.dependencies import startup, shutdown
from app.api.routes import tasks, traces, health, tools
from app.api.middleware.rate_limiter import RateLimiterMiddleware
from app.api.middleware.request_logger import RequestLoggerMiddleware

settings = get_settings()
STATIC_DIR = Path(__file__).resolve().parent / "static"

structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.stdlib.add_log_level,
        structlog.processors.JSONRenderer(),
    ]
)

logger = structlog.get_logger()

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("orion_starting", env=settings.environment)
    await startup()
    logger.info("orion_ready")
    yield
    logger.info("orion_shutting_down")
    await shutdown()

app = FastAPI(
    title="ORION",
    description=(
        "Orchestrated Reasoning and Intelligent Operations Network. "
        "Multi-agent autonomous execution with LangGraph, MCP tool registry, "
        "Redis semantic caching, prompt-injection/PII guardrails, tenacity retries & fallback, "
        "self-correction loops with human-review escalation, and heuristic + LLM-as-judge evaluation."
    ),
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(RequestLoggerMiddleware)
app.add_middleware(RateLimiterMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(tasks.router)
app.include_router(traces.router)
app.include_router(health.router)
app.include_router(tools.router)

@app.get("/ui", include_in_schema=False)
async def ui_console():
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

@app.get("/")
async def root():
    return {
        "system": "ORION",
        "version": "1.1.0",
        "ui": "/ui",
        "docs": "/docs",
        "health": "/health",
        "tools": "/tools",
        "metrics": "/metrics",
    }
