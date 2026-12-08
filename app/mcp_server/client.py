import asyncio
from typing import Any, Dict, List, Optional
from app.mcp_server.registry import ToolRegistry
from app.schemas.mcp import MCPToolCall, MCPToolResult, MCPTool
from app.guardrails.checker import GuardrailChecker, get_guardrail_checker
from app.observability.metrics import guardrail_triggers_total
import structlog

logger = structlog.get_logger()

class MCPClient:

    def __init__(
        self,
        registry: ToolRegistry,
        guardrail: Optional[GuardrailChecker] = None,
    ):
        self.registry = registry
        self.guardrail = guardrail or get_guardrail_checker()

    async def discover_tools(
        self, category: Optional[str] = None
    ) -> List[MCPTool]:
        tools = await self.registry.list_tools(category=category)
        logger.info("tools_discovered", count=len(tools), category=category)
        return tools

    async def call_tool(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        caller_agent: str,
        task_id: str,
    ) -> MCPToolResult:
        call = MCPToolCall(
            tool_name=tool_name,
            arguments=arguments,
            caller_agent=caller_agent,
            task_id=task_id,
        )
        result = await self.registry.execute(call)

        if result.success and result.result is not None:
            check = await self.guardrail.check_tool_output(tool_name, result.result)
            if not check.allowed:
                guardrail_triggers_total.labels(
                    stage="tool_output",
                    reason=check.reason or "injection",
                ).inc()
                logger.warning(
                    "mcp_tool_output_blocked",
                    tool_name=tool_name,
                    caller_agent=caller_agent,
                    task_id=task_id,
                    reason=check.reason,
                    detector=check.detector,
                )
                return result.model_copy(
                    update={
                        "success": False,
                        "result": None,
                        "error": f"Tool output blocked by prompt-injection guardrail ({check.reason})",
                    }
                )

        return result

    async def call_tools_parallel(
        self,
        calls: List[Dict[str, Any]],
        caller_agent: str,
        task_id: str,
    ) -> List[MCPToolResult]:
        tasks = [
            self.call_tool(
                tool_name=c["tool_name"],
                arguments=c["arguments"],
                caller_agent=caller_agent,
                task_id=task_id,
            )
            for c in calls
        ]
        return await asyncio.gather(*tasks, return_exceptions=False)

    def format_tools_for_prompt(self, tools: List[MCPTool]) -> str:
        if not tools:
            return "No tools available."

        lines = ["Available MCP Tools:\n"]
        for tool in tools:
            lines.append(f"- {tool.name} ({tool.category}): {tool.description}")
            params = ", ".join(
                f"{p.name}: {p.type}" for p in tool.parameters if p.required
            )
            if params:
                lines.append(f"  Required params: {params}")

        return "\n".join(lines)
