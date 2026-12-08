from typing import Optional, Dict, Any
from app.agents.base import BaseAgent
from app.schemas.agent import AgentOutput, AgentRole
from app.cache.semantic_cache import SemanticCache
from app.observability.tracer import AgentTracer
from app.mcp_server.client import MCPClient
from app.rag.retriever import HybridRetriever
import structlog

logger = structlog.get_logger()

RESEARCHER_PROMPT = """You are ORION's research specialist.
Your job:
1. Use the provided retrieved context as your primary source when available
2. When retrieved context is empty or partial, provide accurate, structured domain analysis from your knowledge
3. Synthesize key facts, frameworks, and trade-offs clearly
4. Flag conflicts or uncertainty explicitly

Never invoke native function or tool calls. Respond strictly in plain text using the required XML tags.
"""

class ResearcherAgent(BaseAgent):
    def __init__(
        self,
        cache: SemanticCache,
        tracer: AgentTracer,
        mcp_client: MCPClient,
        retriever: HybridRetriever,
        model: str,
    ):
        super().__init__(
            role=AgentRole.RESEARCHER,
            model=model,
            cache=cache,
            tracer=tracer,
            mcp_client=mcp_client,
            system_prompt=RESEARCHER_PROMPT,
        )
        self.retriever = retriever

    async def execute(
        self,
        task_id: str,
        prompt: str,
        context: Optional[Dict[str, Any]] = None,
        iteration: int = 1,
    ) -> AgentOutput:
        research_tools = await self.mcp_client.discover_tools(category="research")
        financial_tools = await self.mcp_client.discover_tools(category="financial")
        all_tools = research_tools + financial_tools
        tools_text = self.mcp_client.format_tools_for_prompt(all_tools)

        retrieved_docs = await self.retriever.retrieve(prompt, top_k=6)
        rag_context = "\n\n".join([
            f"[Source {i+1}]: {doc}" for i, doc in enumerate(retrieved_docs)
        ])

        augmented = (
            f"Research Task: {prompt}\n\n"
            f"Retrieved Context:\n{rag_context or 'None'}\n\n"
            f"Additional Context: {str(context) if context else 'None'}\n\n"
            f"Use the retrieved context first, supplemented by accurate domain knowledge. "
            f"Do not emit tool or function calls; answer directly in the required XML format."
        )

        output = await self._llm_call(
            task_id, augmented, iteration, available_tools_text=tools_text
        )

        output.mcp_tools_called = [
            step.mcp_tool_called
            for step in output.reasoning_trace
            if step.mcp_tool_called
        ]

        return output
