from app.graph.state import AgentState
from app.config import get_settings
import structlog

logger = structlog.get_logger()
settings = get_settings()

def route_after_critic(state: AgentState) -> str:
    needs_correction = state.get("needs_correction", False)
    iteration = state.get("correction_iteration", 1)
    max_loops = state.get("max_loops", settings.max_correction_loops)

    if needs_correction and iteration < max_loops:
        logger.info("routing_correction", iteration=iteration, max=max_loops)
        return "correction"

    if needs_correction and iteration >= max_loops:
        logger.warning("max_loops_hit", task_id=state["task_id"])

    return "synthesize"

def route_after_researcher(state: AgentState) -> str:
    if state.get("require_code", False):
        return "coder"
    return "validator"

def route_after_decompose(state: AgentState) -> str:
    return "researcher"

def route_after_validator(state: AgentState) -> str:
    return "critic"
