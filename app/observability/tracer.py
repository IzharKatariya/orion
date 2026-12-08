import asyncio
from typing import List, Dict, Any
from datetime import datetime
from app.schemas.agent import AgentOutput
import structlog

logger = structlog.get_logger()

class AgentTracer:

    def __init__(self):
        self._store: Dict[str, List[Dict[str, Any]]] = {}
        self._lock = asyncio.Lock()

    async def record(self, output: AgentOutput) -> None:
        entry = {
            "agent_role": output.agent_role,
            "task_id": output.task_id,
            "timestamp": datetime.utcnow().isoformat(),
            "confidence": output.confidence,
            "tokens_used": output.tokens_used,
            "latency_ms": output.latency_ms,
            "cache_hit": output.cache_hit,
            "iteration": output.iteration,
            "model_used": output.model_used,
            "mcp_tools_called": output.mcp_tools_called,
            "reasoning_steps": [
                {
                    "step": t.step,
                    "thought": t.thought,
                    "action": t.action,
                    "observation": t.observation,
                    "mcp_tool": t.mcp_tool_called,
                }
                for t in output.reasoning_trace
            ],
            "output_preview": (
                output.raw_output[:300] + "..."
                if len(output.raw_output) > 300
                else output.raw_output
            ),
        }

        async with self._lock:
            if output.task_id not in self._store:
                self._store[output.task_id] = []
            self._store[output.task_id].append(entry)

        logger.info(
            "trace_recorded",
            task_id=output.task_id,
            agent=output.agent_role,
            steps=len(output.reasoning_trace),
        )

    async def get_traces(self, task_id: str) -> List[Dict[str, Any]]:
        async with self._lock:
            return self._store.get(task_id, [])

    async def get_all_tasks(self) -> List[str]:
        async with self._lock:
            return list(self._store.keys())
