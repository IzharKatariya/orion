import json
import re
from typing import Optional, Dict, Any, List
from openai import AsyncOpenAI
try:
    from langsmith.wrappers import wrap_openai
except ImportError:
    def wrap_openai(client): return client
from app.schemas.agent import AgentRole
from app.cache.semantic_cache import SemanticCache
from app.observability.tracer import AgentTracer
from app.mcp_server.client import MCPClient
from app.agents.llm_retry import resilient_chat_completion, resolve_fallback_model
from app.config import get_settings
import structlog

logger = structlog.get_logger()
settings = get_settings()

SUPERVISOR_PROMPT = """You are ORION's master orchestration agent.
Given a complex task, your job is to:
1. Break it into 2-5 concrete, specific sub-tasks
2. Assign each to the right specialist: researcher, coder, validator, critic
3. Order them so dependencies are respected - research before coding,
   validate after coding
4. Specify a synthesis strategy

Return ONLY valid JSON with this schema:
{
  "sub_tasks": [
    {
      "id": 1,
      "description": "...",
      "assigned_agent": "researcher|coder|validator|critic",
      "depends_on": []
    }
  ],
  "synthesis_strategy": "..."
}
"""

class SupervisorAgent:

    def __init__(
        self,
        cache: SemanticCache,
        tracer: AgentTracer,
        mcp_client: MCPClient,
        model: str,
    ):
        self.role = AgentRole.SUPERVISOR
        self.model = model
        self.cache = cache
        self.tracer = tracer
        self.mcp_client = mcp_client
        self.last_tokens_used: int = 0

        self.client = wrap_openai(AsyncOpenAI(
            api_key=settings.groq_api_key,
            base_url="https://api.groq.com/openai/v1",
            max_retries=0,
            timeout=settings.llm_timeout_seconds,
        ))

    async def decompose(
        self,
        task_id: str,
        task: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        cache_key = f"decompose::{task}"
        cached = await self.cache.get(cache_key, namespace="supervisor_decompose")
        if (
            isinstance(cached, dict)
            and isinstance(cached.get("output"), dict)
            and cached.get("role") in (None, "supervisor_decompose")
        ):
            self.last_tokens_used = 0
            logger.info("decompose_cache_hit", task_id=task_id)
            return cached["output"]

        all_tools = await self.mcp_client.discover_tools()
        tools_summary = self.mcp_client.format_tools_for_prompt(all_tools)

        prompt = (
            f"Complex Task: {task}\n\n"
            f"Context: {json.dumps(context) if context else 'None'}\n\n"
            f"Available MCP Tools (agents can call these):\n{tools_summary}\n\n"
            f"Decompose this task into sub-tasks."
        )

        response, actual_model = await resilient_chat_completion(
            client=self.client,
            primary_model=self.model,
            fallback_model=resolve_fallback_model(self.model),
            role=self.role.value,
            task_id=task_id,
            messages=[
                {"role": "system", "content": SUPERVISOR_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=450,
            reasoning_effort="low",
            response_format={"type": "json_object"},
            extra_body={"tool_choice": "none"},
        )

        self.last_tokens_used = response.usage.total_tokens if getattr(response, "usage", None) else 0
        plan = json.loads(response.choices[0].message.content or "{}")
        await self.cache.set(cache_key, {"role": "supervisor_decompose", "output": plan}, namespace="supervisor_decompose")

        logger.info(
            "decomposed",
            task_id=task_id,
            model=actual_model,
            subtasks=len(plan.get("sub_tasks", [])),
        )
        return plan

    async def synthesize(
        self,
        task_id: str,
        original_task: str,
        sub_results: List[Dict[str, Any]],
        strategy: str,
    ) -> str:
        results_text = "\n\n".join([
            f"=== {r['agent'].upper()} ===\n{r['output']}"
            for r in sub_results
        ])

        prompt = (
            f"Original Task: {original_task}\n\n"
            f"Strategy: {strategy}\n\n"
            f"Agent Outputs:\n{results_text}\n\n"
            f"Synthesize into one complete, non-redundant final answer."
        )

        response, actual_model = await resilient_chat_completion(
            client=self.client,
            primary_model=self.model,
            fallback_model=resolve_fallback_model(self.model),
            role=self.role.value,
            task_id=task_id,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Combine the specialist agent outputs into one clear, "
                        "complete, user-facing final answer that directly addresses "
                        "the original task. Remove redundancy and resolve conflicts. "
                        "Never output internal review critiques or raw XML tags "
                        "(<thought>, <action>, <observation>, <answer>, <confidence>)."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=1100,
            reasoning_effort="low",
            extra_body={"tool_choice": "none"},
        )

        self.last_tokens_used = response.usage.total_tokens if getattr(response, "usage", None) else 0
        final_text = response.choices[0].message.content or ""
        final_text = re.sub(r"<think>.*?</think>", "", final_text, flags=re.DOTALL)
        final_text = re.sub(r"<confidence>.*?</confidence>", "", final_text, flags=re.DOTALL)
        final_text = re.sub(r"</?(?:answer|thought|action|observation)>", "", final_text)
        final_text = final_text.strip()

        logger.info("synthesized", task_id=task_id, model=actual_model)
        return final_text
