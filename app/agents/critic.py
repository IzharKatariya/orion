import re
from typing import Optional, Dict, Any
from app.agents.base import BaseAgent
from app.schemas.agent import AgentOutput, AgentRole
from app.cache.semantic_cache import SemanticCache
from app.observability.tracer import AgentTracer
from app.mcp_server.client import MCPClient
import structlog

logger = structlog.get_logger()

CRITIC_PROMPT = """You are ORION's adversarial critic.
Your job is to decide whether the pipeline output meets the quality bar.

Rules:
- If confidence >= threshold: output APPROVE in your <answer>
- If confidence < threshold: output REJECT in your <answer>, followed by
  SPECIFIC correction directives. Vague feedback is useless.
  Name exactly what is wrong and exactly what needs to change.
- Be adversarial. Your criticism makes every iteration better.
- Do not approve just because the output looks long or detailed.
  Approve because it is actually correct and complete.
"""

class CriticAgent(BaseAgent):
    def __init__(
        self,
        cache: SemanticCache,
        tracer: AgentTracer,
        mcp_client: MCPClient,
        model: str,
        confidence_threshold: float,
    ):
        super().__init__(
            role=AgentRole.CRITIC,
            model=model,
            cache=cache,
            tracer=tracer,
            mcp_client=mcp_client,
            system_prompt=CRITIC_PROMPT,
        )
        self.confidence_threshold = confidence_threshold

    async def execute(
        self,
        task_id: str,
        prompt: str,
        context: Optional[Dict[str, Any]] = None,
        iteration: int = 1,
    ) -> AgentOutput:
        ctx = context or {}
        current_conf = ctx.get("current_confidence", 0.0)

        critic_prompt = (
            f"Original Task: {ctx.get('original_task', prompt)}\n\n"
            f"Validator Assessment:\n{ctx.get('validator_output', 'N/A')}\n\n"
            f"Current Confidence: {current_conf:.2f}\n"
            f"Required Threshold: {self.confidence_threshold:.2f}\n\n"
            f"APPROVE or REJECT? If REJECT, give specific correction directives."
        )

        output = await self._llm_call(task_id, critic_prompt, iteration)

        upper_out = output.raw_output.upper()
        has_reject = bool(re.search(r"\bREJECT\b", upper_out))
        has_approve = bool(re.search(r"\bAPPROVE\b", upper_out)) and not bool(
            re.search(r"\b(?:CANNOT|DO NOT|DON'T|NOT|UNABLE TO)\s+APPROVE\b", upper_out)
        )
        if has_reject and not has_approve:
            decision = "REJECT"
        elif output.confidence >= self.confidence_threshold or has_approve:
            decision = "APPROVE"
        else:
            decision = "REJECT"

        output.structured_output = {
            "decision": decision,
            "needs_correction": decision == "REJECT",
            "threshold": self.confidence_threshold,
            "current_confidence": output.confidence,
        }

        logger.info(
            "critic_decision",
            task_id=task_id,
            decision=decision,
            iteration=iteration,
            confidence=output.confidence,
        )
        return output
