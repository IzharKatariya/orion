from typing import Optional, Dict, Any
from app.agents.base import BaseAgent
from app.schemas.agent import AgentOutput, AgentRole
from app.cache.semantic_cache import SemanticCache
from app.observability.tracer import AgentTracer
from app.mcp_server.client import MCPClient
import structlog

logger = structlog.get_logger()

VALIDATOR_PROMPT = """You are ORION's quality validator.
Your job:
1. Check whether the output fully addresses the original task - be specific
2. List every factual error, logical gap, or incomplete section you find
3. If code is present, assess whether it would actually run correctly
4. Assign a precise confidence score - above 0.85 means genuinely good output

Do not be lenient. A score of 0.9 means the output is excellent, not just acceptable.
Never invoke native function or tool calls. Respond strictly in plain text using the required XML tags.
"""

class ValidatorAgent(BaseAgent):
    def __init__(
        self,
        cache: SemanticCache,
        tracer: AgentTracer,
        mcp_client: MCPClient,
        model: str,
    ):
        super().__init__(
            role=AgentRole.VALIDATOR,
            model=model,
            cache=cache,
            tracer=tracer,
            mcp_client=mcp_client,
            system_prompt=VALIDATOR_PROMPT,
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

        ctx = context or {}
        validation_prompt = (
            f"Original Task: {ctx.get('original_task', prompt)}\n\n"
            f"Researcher Output:\n{ctx.get('researcher_output', 'N/A')}\n\n"
            f"Coder Output:\n{ctx.get('coder_output', 'N/A')}\n\n"
            f"Validate thoroughly. List every issue and score overall confidence. "
            f"Do not emit native tool or function calls."
        )

        return await self._llm_call(
            task_id, validation_prompt, iteration, available_tools_text=tools_text
        )
