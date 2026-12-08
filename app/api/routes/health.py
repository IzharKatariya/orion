from fastapi import APIRouter, Depends
from app.dependencies import get_cache, get_mcp_registry
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import PlainTextResponse
from app.observability.metrics import REGISTRY

router = APIRouter(tags=["system"])

@router.get("/health")
async def health(
    cache=Depends(get_cache),
    mcp_registry=Depends(get_mcp_registry),
):
    return {
        "status": "healthy",
        "redis": "connected" if cache.redis else "disconnected",
        "mcp_tools_registered": mcp_registry.tool_count,
    }

@router.get("/metrics", response_class=PlainTextResponse)
async def metrics():
    return PlainTextResponse(
        generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST
    )
