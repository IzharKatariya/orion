import asyncio
from typing import Dict, List, Optional, Callable, Any
from app.schemas.mcp import MCPTool, MCPToolCall, MCPToolResult
import structlog
import time

logger = structlog.get_logger()

class ToolRegistry:

    def __init__(self):
        self._tools: Dict[str, tuple[MCPTool, Callable]] = {}
        self._lock = asyncio.Lock()

    async def register(self, tool: MCPTool, handler: Callable) -> None:
        async with self._lock:
            if tool.name in self._tools:
                logger.warning("tool_overwritten", name=tool.name)
            self._tools[tool.name] = (tool, handler)
            logger.info("tool_registered", name=tool.name, category=tool.category)

    async def list_tools(self, category: Optional[str] = None) -> List[MCPTool]:
        async with self._lock:
            tools = [meta for meta, _ in self._tools.values()]
            if category:
                tools = [t for t in tools if t.category == category]
            return tools

    async def get_tool(self, name: str) -> Optional[tuple[MCPTool, Callable]]:
        async with self._lock:
            return self._tools.get(name)

    async def execute(self, call: MCPToolCall) -> MCPToolResult:
        entry = await self.get_tool(call.tool_name)

        if not entry:
            logger.error("tool_not_found", name=call.tool_name,
                         caller=call.caller_agent)
            return MCPToolResult(
                tool_name=call.tool_name,
                success=False,
                error=f"Tool '{call.tool_name}' not found in registry",
            )

        tool_meta, handler = entry
        start = time.monotonic()

        try:
            result = await handler(**call.arguments)
            elapsed = (time.monotonic() - start) * 1000
            logger.info(
                "tool_executed",
                name=call.tool_name,
                caller=call.caller_agent,
                task_id=call.task_id,
                latency_ms=round(elapsed, 2),
            )
            return MCPToolResult(
                tool_name=call.tool_name,
                success=True,
                result=result,
                execution_ms=round(elapsed, 2),
            )
        except Exception as e:
            elapsed = (time.monotonic() - start) * 1000
            logger.error(
                "tool_execution_failed",
                name=call.tool_name,
                error=str(e),
                caller=call.caller_agent,
            )
            return MCPToolResult(
                tool_name=call.tool_name,
                success=False,
                error=str(e),
                execution_ms=round(elapsed, 2),
                confidence=0.0,
            )

    @property
    def tool_count(self) -> int:
        return len(self._tools)
