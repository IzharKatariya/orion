from fastapi import APIRouter, Depends
from app.dependencies import get_mcp_client
from app.schemas.mcp import MCPTool
from typing import List, Optional

router = APIRouter(prefix="/tools", tags=["mcp"])

@router.get("/", response_model=List[MCPTool])
async def list_tools(
    category: Optional[str] = None,
    mcp_client=Depends(get_mcp_client),
):
    return await mcp_client.discover_tools(category=category)
