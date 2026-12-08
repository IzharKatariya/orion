import time
import re
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List
from openai import AsyncOpenAI
try:
    from langsmith.wrappers import wrap_openai
except ImportError:
    def wrap_openai(client): return client
from app.schemas.agent import AgentOutput, AgentRole, ThoughtStep
from app.cache.semantic_cache import SemanticCache
from app.observability.tracer import AgentTracer
from app.mcp_server.client import MCPClient
from app.agents.llm_retry import resilient_chat_completion, resolve_fallback_model
from app.config import get_settings
import structlog

logger = structlog.get_logger()
settings = get_settings()

try:
    from langsmith import traceable
    _LANGSMITH_AVAILABLE = True
except ImportError:
    _LANGSMITH_AVAILABLE = False
    def traceable(*args, **kwargs):
        def decorator(fn): return fn
        return decorator

COT_SUFFIX = """

Structure your output EXACTLY like this - do not deviate:

<thought>What you are thinking about the task</thought>
<action>What you plan to do next</action>
<observation>What you found or produced</observation>

Repeat thought/action/observation blocks as many times as needed.

<answer>Your final complete answer here</answer>
<confidence>A number between 0.0 and 1.0</confidence>

Do NOT invoke external tools or function calls. Output plain text only using the exact XML tags above.
"""

ROLE_MAX_TOKENS = {
    AgentRole.RESEARCHER: 1000,
    AgentRole.CODER: 1200,
    AgentRole.VALIDATOR: 800,
    AgentRole.CRITIC: 750,
}

class BaseAgent(ABC):

    def __init__(
        self,
        role: AgentRole,
        model: str,
        cache: SemanticCache,
        tracer: AgentTracer,
        mcp_client: MCPClient,
        system_prompt: str,
    ):
        self.role = role
        self.model = model
        self.cache = cache
        self.tracer = tracer
        self.mcp_client = mcp_client
        self.system_prompt = system_prompt

        self.client = wrap_openai(AsyncOpenAI(
            api_key=settings.groq_api_key,
            base_url="https://api.groq.com/openai/v1",
            max_retries=0,
            timeout=settings.llm_timeout_seconds,
        ))

    @abstractmethod
    async def execute(
        self,
        task_id: str,
        prompt: str,
        context: Optional[Dict[str, Any]] = None,
        iteration: int = 1,
    ) -> AgentOutput:
        pass

    @traceable(run_type="llm", name="agent_llm_call")
    async def _llm_call(
        self,
        task_id: str,
        prompt: str,
        iteration: int = 1,
        available_tools_text: str = "",
    ) -> AgentOutput:
        start = time.monotonic()

        cached = (
            await self.cache.get(prompt, namespace=self.role.value)
            if iteration == 1
            else None
        )
        if (
            isinstance(cached, dict)
            and isinstance(cached.get("output"), str)
            and cached.get("role") in (None, self.role.value)
        ):
            logger.info("cache_hit", agent=self.role, task_id=task_id)
            cached_out = AgentOutput(
                agent_role=self.role,
                task_id=task_id,
                input_prompt=prompt,
                raw_output=cached["output"],
                confidence=cached.get("confidence", 0.7),
                reasoning_trace=cached.get("trace", []),
                tokens_used=0,
                latency_ms=0.0,
                model_used=self.model,
                cache_hit=True,
                iteration=iteration,
            )
            await self.tracer.record(cached_out)
            return cached_out

        full_system = self.system_prompt
        full_system += COT_SUFFIX

        response, actual_model = await resilient_chat_completion(
            client=self.client,
            primary_model=self.model,
            fallback_model=resolve_fallback_model(self.model),
            role=self.role.value,
            task_id=task_id,
            messages=[
                {"role": "system", "content": full_system},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=ROLE_MAX_TOKENS.get(self.role, 1000),
            reasoning_effort="low",
            extra_body={"tool_choice": "none"},
        )

        latency_ms = (time.monotonic() - start) * 1000
        raw = response.choices[0].message.content or ""
        tokens = response.usage.total_tokens if response.usage else 0

        trace, clean_output, confidence = self._parse_cot(raw)

        output = AgentOutput(
            agent_role=self.role,
            task_id=task_id,
            input_prompt=prompt,
            raw_output=clean_output,
            confidence=confidence,
            reasoning_trace=trace,
            tokens_used=tokens,
            latency_ms=latency_ms,
            model_used=actual_model,
            cache_hit=False,
            iteration=iteration,
        )

        if iteration == 1:
            await self.cache.set(
                prompt,
                {
                    "role": self.role.value,
                    "output": clean_output,
                    "confidence": confidence,
                    "trace": [t.model_dump() for t in trace],
                },
                namespace=self.role.value,
            )
        await self.tracer.record(output)

        logger.info(
            "llm_call_done",
            agent=self.role,
            task_id=task_id,
            model=actual_model,
            tokens=tokens,
            latency_ms=round(latency_ms, 2),
            confidence=confidence,
        )
        return output

    def _parse_cot(
        self, raw: str
    ) -> tuple[List[ThoughtStep], str, float]:
        thoughts = []
        step_num = 1

        thought_blocks = re.findall(r"<thought>(.*?)</thought>", raw, re.DOTALL)
        action_blocks = re.findall(r"<action>(.*?)</action>", raw, re.DOTALL)
        obs_blocks = re.findall(r"<observation>(.*?)</observation>", raw, re.DOTALL)

        for i, thought in enumerate(thought_blocks):
            action = action_blocks[i].strip() if i < len(action_blocks) else None
            mcp_tool = None
            if action and action.startswith("CALL_TOOL:"):
                mcp_tool = action.split("(")[0].replace("CALL_TOOL:", "").strip()

            thoughts.append(ThoughtStep(
                step=step_num,
                thought=thought.strip(),
                action=action,
                observation=obs_blocks[i].strip() if i < len(obs_blocks) else None,
                mcp_tool_called=mcp_tool,
            ))
            step_num += 1

        answer_match = re.search(r"<answer>(.*?)</answer>", raw, re.DOTALL)
        clean_output = answer_match.group(1).strip() if answer_match else raw

        conf_match = re.search(r"<confidence>([\d.]+)</confidence>", raw)
        confidence = float(conf_match.group(1)) if conf_match else 0.7

        return thoughts, clean_output, confidence
