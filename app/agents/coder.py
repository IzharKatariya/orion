import ast
import re
from typing import Optional, Dict, Any
from app.agents.base import BaseAgent
from app.schemas.agent import AgentOutput, AgentRole
from app.cache.semantic_cache import SemanticCache
from app.observability.tracer import AgentTracer
from app.mcp_server.client import MCPClient
import structlog

logger = structlog.get_logger()

CODER_PROMPT = """You are ORION's Python engineering specialist.
Your job:
1. Write clean, production-grade Python with type hints, docstrings, and error handling
2. Verify edge cases, syntax, and logic carefully before answering
3. Base your implementation on research findings when provided
4. Follow PEP 8. No bare excepts. No magic numbers without comments.

Wrap all code blocks in <code> tags inside your <answer>.
Never invoke native function or tool calls. Respond strictly in plain text using the required XML tags.
"""

class CoderAgent(BaseAgent):
    def __init__(
        self,
        cache: SemanticCache,
        tracer: AgentTracer,
        mcp_client: MCPClient,
        model: str,
    ):
        super().__init__(
            role=AgentRole.CODER,
            model=model,
            cache=cache,
            tracer=tracer,
            mcp_client=mcp_client,
            system_prompt=CODER_PROMPT,
        )

    async def execute(
        self,
        task_id: str,
        prompt: str,
        context: Optional[Dict[str, Any]] = None,
        iteration: int = 1,
    ) -> AgentOutput:
        code_tools = await self.mcp_client.discover_tools(category="code")
        tools_text = self.mcp_client.format_tools_for_prompt(code_tools)

        research_ctx = ""
        if context and context.get("researcher_output"):
            research_ctx = (
                f"\nResearch findings to use:\n{context['researcher_output']}"
            )

        full_prompt = (
            f"Coding Task: {prompt}"
            f"{research_ctx}\n\n"
            f"Write complete production Python. Do not emit native tool or function calls; "
            f"wrap all code in <code> tags inside <answer>."
        )

        output = await self._llm_call(
            task_id, full_prompt, iteration, available_tools_text=tools_text
        )

        passed, note = self._syntax_check(output.raw_output)
        if not passed:
            output.confidence = max(0.3, output.confidence - 0.2)
            logger.warning("syntax_check_failed", task_id=task_id, note=note)

        output.mcp_tools_called = [
            step.mcp_tool_called
            for step in output.reasoning_trace
            if step.mcp_tool_called
        ]

        return output

    def _syntax_check(self, text: str) -> tuple[bool, str]:
        code_blocks = re.findall(r"<code>(.*?)</code>", text, re.DOTALL)
        if not code_blocks:
            code_blocks = re.findall(r"```python(.*?)```", text, re.DOTALL)
        if not code_blocks:
            return True, "no code blocks found"
        for block in code_blocks:
            try:
                ast.parse(block.strip())
            except SyntaxError as e:
                return False, str(e)
        return True, "ok"
