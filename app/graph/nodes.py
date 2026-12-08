import time
from app.graph.state import AgentState
from app.schemas.task import TaskStatus
from app.schemas.agent import AgentTrace
from app.agents.supervisor import SupervisorAgent
from app.agents.researcher import ResearcherAgent
from app.agents.coder import CoderAgent
from app.agents.validator import ValidatorAgent
from app.agents.critic import CriticAgent
from app.evaluation.trulens_eval import TruLensEvaluator
from app.observability.metrics import correction_loops_total, human_escalations_total
import structlog

logger = structlog.get_logger()

async def decompose_node(state: AgentState, supervisor: SupervisorAgent) -> AgentState:
    state["status"] = TaskStatus.DECOMPOSING
    plan = await supervisor.decompose(
        task_id=state["task_id"],
        task=state["original_task"],
        context=state.get("context"),
    )
    state["sub_tasks"] = [st["description"] for st in plan.get("sub_tasks", [])]
    state["current_sub_task_index"] = 0
    sup_tokens = getattr(supervisor, "last_tokens_used", 0)
    if isinstance(sup_tokens, int):
        state["total_tokens"] = state.get("total_tokens", 0) + sup_tokens
    return state

async def researcher_node(
    state: AgentState,
    agent: ResearcherAgent,
    evaluator: TruLensEvaluator,
) -> AgentState:
    state["status"] = TaskStatus.EXECUTING
    task_id = state["task_id"]
    iteration = state["correction_iteration"]

    task_prompt = state["original_task"]
    if iteration > 1 and state.get("critic_output"):
        task_prompt = (
            f"{task_prompt}\n\n"
            f"=== PREVIOUS CRITIC FEEDBACK (Iteration {iteration - 1}) ===\n"
            f"{state['critic_output'].raw_output}\n"
            f"Address every point above directly."
        )

    output = await agent.execute(
        task_id=task_id,
        prompt=task_prompt,
        context=state.get("context"),
        iteration=iteration,
    )

    eval_result = await evaluator.evaluate(
        task_id=task_id,
        agent_role="researcher",
        question=state["original_task"],
        answer=output.raw_output,
        context=output.raw_output,
    )

    state["researcher_output"] = output
    state["current_confidence"] = output.confidence
    state["total_tokens"] += output.tokens_used
    state["total_latency_ms"] += output.latency_ms
    state["mcp_tools_used"].extend(output.mcp_tools_called)

    state["all_traces"].append(AgentTrace(
        task_id=task_id,
        agent_role=output.agent_role,
        thoughts=output.reasoning_trace,
        final_answer=output.raw_output,
        confidence=output.confidence,
        metadata={
            "eval_score": eval_result.metrics.overall_score,
            "cache_hit": output.cache_hit,
            "mcp_tools": output.mcp_tools_called,
        },
    ))

    return state

async def coder_node(
    state: AgentState,
    agent: CoderAgent,
    evaluator: TruLensEvaluator,
) -> AgentState:
    task_id = state["task_id"]
    iteration = state["correction_iteration"]

    context = {
        "researcher_output": (
            state["researcher_output"].raw_output
            if state.get("researcher_output") else ""
        ),
        **(
            {"critic_feedback": state["critic_output"].raw_output}
            if iteration > 1 and state.get("critic_output")
            else {}
        ),
        **(state.get("context") or {}),
    }

    output = await agent.execute(
        task_id=task_id,
        prompt=state["original_task"],
        context=context,
        iteration=iteration,
    )

    eval_result = await evaluator.evaluate(
        task_id=task_id,
        agent_role="coder",
        question=state["original_task"],
        answer=output.raw_output,
        context=context.get("researcher_output", ""),
    )

    state["coder_output"] = output
    state["current_confidence"] = min(state["current_confidence"], output.confidence)
    state["total_tokens"] += output.tokens_used
    state["total_latency_ms"] += output.latency_ms
    state["mcp_tools_used"].extend(output.mcp_tools_called)

    state["all_traces"].append(AgentTrace(
        task_id=task_id,
        agent_role=output.agent_role,
        thoughts=output.reasoning_trace,
        final_answer=output.raw_output,
        confidence=output.confidence,
        metadata={
            "eval_score": eval_result.metrics.overall_score,
            "mcp_tools": output.mcp_tools_called,
        },
    ))

    return state

async def validator_node(
    state: AgentState,
    agent: ValidatorAgent,
    evaluator: TruLensEvaluator,
) -> AgentState:
    task_id = state["task_id"]
    iteration = state["correction_iteration"]

    context = {
        "original_task": state["original_task"],
        "researcher_output": (
            state["researcher_output"].raw_output
            if state.get("researcher_output") else ""
        ),
        "coder_output": (
            state["coder_output"].raw_output
            if state.get("coder_output") else ""
        ),
    }

    output = await agent.execute(
        task_id=task_id,
        prompt=state["original_task"],
        context=context,
        iteration=iteration,
    )

    combined = context["researcher_output"] + "\n" + context["coder_output"]
    eval_result = await evaluator.evaluate(
        task_id=task_id,
        agent_role="validator",
        question=state["original_task"],
        answer=output.raw_output,
        context=combined,
    )

    state["validator_output"] = output
    state["current_confidence"] = output.confidence
    state["total_tokens"] += output.tokens_used
    state["total_latency_ms"] += output.latency_ms

    state["all_traces"].append(AgentTrace(
        task_id=task_id,
        agent_role=output.agent_role,
        thoughts=output.reasoning_trace,
        final_answer=output.raw_output,
        confidence=output.confidence,
        metadata={"eval_score": eval_result.metrics.overall_score},
    ))

    return state

async def critic_node(
    state: AgentState,
    agent: CriticAgent,
    evaluator: TruLensEvaluator,
) -> AgentState:
    task_id = state["task_id"]
    iteration = state["correction_iteration"]

    context = {
        "original_task": state["original_task"],
        "validator_output": (
            state["validator_output"].raw_output
            if state.get("validator_output") else ""
        ),
        "current_confidence": state["current_confidence"],
    }

    output = await agent.execute(
        task_id=task_id,
        prompt=state["original_task"],
        context=context,
        iteration=iteration,
    )

    eval_result = await evaluator.evaluate(
        task_id=task_id,
        agent_role="critic",
        question=state["original_task"],
        answer=output.raw_output,
        context=context.get("validator_output", ""),
    )

    state["critic_output"] = output
    state["needs_correction"] = output.structured_output.get("needs_correction", False)
    state["total_tokens"] += output.tokens_used
    state["total_latency_ms"] += output.latency_ms

    state["all_traces"].append(AgentTrace(
        task_id=task_id,
        agent_role=output.agent_role,
        thoughts=output.reasoning_trace,
        final_answer=output.raw_output,
        confidence=output.confidence,
        metadata={
            "decision": output.structured_output.get("decision"),
            "eval_score": eval_result.metrics.overall_score,
        },
    ))

    return state

async def correction_node(state: AgentState) -> AgentState:
    state["correction_iteration"] += 1
    state["status"] = TaskStatus.CORRECTING
    correction_loops_total.inc()
    logger.info(
        "correction_loop",
        task_id=state["task_id"],
        iteration=state["correction_iteration"],
    )
    return state

async def synthesize_node(
    state: AgentState, supervisor: SupervisorAgent
) -> AgentState:
    sub_results = []
    for key, label in [
        ("researcher_output", "researcher"),
        ("coder_output", "coder"),
    ]:
        if state.get(key):
            sub_results.append({
                "agent": label,
                "output": state[key].raw_output,
            })
    if not sub_results and state.get("validator_output"):
        sub_results.append({
            "agent": "validator",
            "output": state["validator_output"].raw_output,
        })

    final = await supervisor.synthesize(
        task_id=state["task_id"],
        original_task=state["original_task"],
        sub_results=sub_results,
        strategy="Merge all outputs into one complete, non-redundant answer.",
    )

    state["final_output"] = final
    sup_tokens = getattr(supervisor, "last_tokens_used", 0)
    if isinstance(sup_tokens, int):
        state["total_tokens"] = state.get("total_tokens", 0) + sup_tokens
    state["evaluation_complete"] = True

    needs_correction = state.get("needs_correction", False)
    critic_output = state.get("critic_output")
    threshold = state.get("confidence_threshold", 0.75)
    critic_conf = (
        critic_output.confidence
        if critic_output is not None
        else state.get("current_confidence", 0.0)
    )

    escalation_reason = None
    reason_label = None
    if needs_correction:
        escalation_reason = (
            f"Critic still requested revision after max_loops={state.get('max_loops')} "
            f"(confidence={critic_conf:.2f}, threshold={threshold:.2f})"
        )
        reason_label = "max_loops_exhausted"
    elif critic_output is not None and critic_conf < threshold:
        escalation_reason = (
            f"Critic confidence {critic_conf:.2f} below threshold {threshold:.2f}"
        )
        reason_label = "low_confidence"

    if escalation_reason and reason_label:
        state["status"] = TaskStatus.NEEDS_REVIEW
        state["escalated"] = True
        state["escalation_reason"] = escalation_reason
        human_escalations_total.labels(reason=reason_label).inc()
        logger.warning(
            "task_escalated_for_human_review",
            task_id=state["task_id"],
            reason=escalation_reason,
            iterations=state.get("correction_iteration", 1),
        )
    else:
        state["status"] = TaskStatus.COMPLETED
        state["escalated"] = False
        state["escalation_reason"] = None

    return state
