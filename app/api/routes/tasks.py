import asyncio
import json
import uuid
import time
from datetime import datetime
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from app.schemas.task import (
    FeedbackRequest,
    FeedbackResponse,
    TaskRequest,
    TaskResponse,
    TaskStatus,
)
from app.graph.state import AgentState
from app.dependencies import get_cache, get_graph
from app.config import get_settings
from app.guardrails.checker import get_guardrail_checker
from app.observability.metrics import (
    active_tasks,
    guardrail_triggers_total,
    pii_redactions_total,
    task_completions_total,
    task_feedback_total,
    task_latency_ms,
)
import structlog

router = APIRouter(prefix="/tasks", tags=["tasks"])
logger = structlog.get_logger()
settings = get_settings()

_task_store: dict[str, TaskResponse] = {}
_feedback_store: dict[str, FeedbackResponse] = {}

def _resolve_redis_client(cache) -> Optional[object]:
    for attr in ("redis", "_redis", "client", "_client"):
        candidate = getattr(cache, attr, None)
        if candidate is not None and hasattr(candidate, "set") and hasattr(candidate, "lpush"):
            return candidate
    return None

@router.post("/", response_model=TaskResponse, status_code=202)
async def submit_task(
    request: TaskRequest,
    background_tasks: BackgroundTasks,
    graph=Depends(get_graph),
):
    task_id = str(uuid.uuid4())
    checker = get_guardrail_checker()
    check, sanitized_context = await checker.check_input(request.task, request.context)

    if not check.allowed:
        guardrail_triggers_total.labels(
            stage="input",
            reason=check.reason or "injection",
        ).inc()
        task_completions_total.labels(status="blocked").inc()
        logger.warning(
            "task_blocked_by_guardrail",
            task_id=task_id,
            reason=check.reason,
            detector=check.detector,
        )
        blocked_response = TaskResponse(
            task_id=task_id,
            status=TaskStatus.BLOCKED,
            completed_at=datetime.utcnow(),
            final_output=(
                "Request blocked by ORION safety guardrails: "
                f"potential prompt injection detected ({check.reason})."
            ),
            guardrail_triggered=True,
            error=f"Guardrail refusal: {check.reason}",
            trace_id=task_id,
        )
        _task_store[task_id] = blocked_response
        return blocked_response

    for pii_type in check.pii_redacted:
        pii_redactions_total.labels(pii_type=pii_type).inc()

    if check.pii_redacted:
        logger.info("task_pii_redacted", task_id=task_id, pii_types=check.pii_redacted)

    sanitized_request = request.model_copy(
        update={"task": check.sanitized_text, "context": sanitized_context}
    )

    response = TaskResponse(
        task_id=task_id,
        status=TaskStatus.PENDING,
        pii_redacted=check.pii_redacted,
    )
    _task_store[task_id] = response

    background_tasks.add_task(_run, task_id, sanitized_request, graph)
    logger.info("task_queued", task_id=task_id, task=sanitized_request.task[:60])
    return response

@router.get("/needs-review", response_model=list[TaskResponse])
async def list_needs_review(limit: int = 20):
    flagged = [
        t for t in _task_store.values()
        if t.status == TaskStatus.NEEDS_REVIEW or t.escalated
    ]
    return flagged[-limit:]

@router.get("/feedback", response_model=list[FeedbackResponse])
async def list_feedback(limit: int = 50):
    return list(_feedback_store.values())[-limit:]

@router.post("/{task_id}/feedback", response_model=FeedbackResponse)
async def submit_feedback(
    task_id: str,
    body: FeedbackRequest,
    cache=Depends(get_cache),
):
    task = _task_store.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"task {task_id} not found")

    persisted_to = "memory"
    submitted_at = datetime.utcnow()
    payload = {
        "task_id": task_id,
        "rating": body.rating,
        "comment": body.comment,
        "task_status": task.status.value,
        "escalated": task.escalated,
        "final_confidence": task.final_confidence,
        "submitted_at": submitted_at.isoformat(),
    }

    redis_client = _resolve_redis_client(cache)
    if redis_client is not None:
        try:
            encoded = json.dumps(payload)
            await redis_client.set(f"orion:feedback:{task_id}", encoded)
            await redis_client.lpush("orion:feedback:all", encoded)
            persisted_to = "redis"
        except Exception as exc:
            logger.warning("feedback_redis_persist_failed", task_id=task_id, error=str(exc))

    record = FeedbackResponse(
        task_id=task_id,
        rating=body.rating,
        comment=body.comment,
        submitted_at=submitted_at,
        persisted_to=persisted_to,
    )
    _feedback_store[task_id] = record
    task.feedback = record
    task_feedback_total.labels(rating=body.rating).inc()
    logger.info("task_feedback_recorded", task_id=task_id, rating=body.rating, persisted_to=persisted_to)
    return record

@router.get("/{task_id}", response_model=TaskResponse)
async def get_task(task_id: str):
    task = _task_store.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"task {task_id} not found")
    return task

@router.get("/", response_model=list[TaskResponse])
async def list_tasks(limit: int = 20):
    return list(_task_store.values())[-limit:]

async def _run(task_id: str, request: TaskRequest, graph):
    start = time.monotonic()
    active_tasks.inc()

    initial: AgentState = {
        "task_id": task_id,
        "original_task": request.task,
        "context": request.context,
        "sub_tasks": [],
        "current_sub_task_index": 0,
        "researcher_output": None,
        "coder_output": None,
        "validator_output": None,
        "critic_output": None,
        "correction_iteration": 1,
        "max_loops": request.max_loops or settings.max_correction_loops,
        "needs_correction": False,
        "current_confidence": 0.0,
        "confidence_threshold": settings.confidence_threshold,
        "final_output": None,
        "status": TaskStatus.PENDING,
        "error": None,
        "escalated": False,
        "escalation_reason": None,
        "all_traces": [],
        "total_tokens": 0,
        "total_latency_ms": 0.0,
        "require_code": request.require_code,
        "evaluation_complete": False,
        "mcp_tools_used": [],
    }

    try:
        _task_store[task_id].status = TaskStatus.EXECUTING
        final = await asyncio.wait_for(
            graph.ainvoke(initial),
            timeout=settings.pipeline_timeout_seconds,
        )
        elapsed = (time.monotonic() - start) * 1000
        task_latency_ms.observe(elapsed)
        task_completions_total.labels(status=final["status"].value).inc()

        agent_outputs = [
            final.get("researcher_output"),
            final.get("coder_output"),
            final.get("validator_output"),
            final.get("critic_output"),
        ]
        any_cache_hit = any(
            getattr(out, "cache_hit", False) for out in agent_outputs if out is not None
        )
        langsmith_url = (
            f"https://smith.langchain.com/projects"
            if settings.langsmith_api_key
            else None
        )

        _task_store[task_id] = TaskResponse(
            task_id=task_id,
            status=final["status"],
            created_at=_task_store[task_id].created_at,
            completed_at=datetime.utcnow(),
            final_output=final.get("final_output"),
            total_tokens=final.get("total_tokens", 0),
            total_latency_ms=elapsed,
            final_confidence=final.get("current_confidence", 0.0),
            trace_id=task_id,
            pii_redacted=_task_store[task_id].pii_redacted,
            escalated=final.get("escalated", False),
            escalation_reason=final.get("escalation_reason"),
            correction_iterations=final.get("correction_iteration", 1),
            sub_tasks=final.get("sub_tasks", []),
            cache_hit=any_cache_hit,
            langsmith_url=langsmith_url,
        )
    except asyncio.TimeoutError:
        elapsed = (time.monotonic() - start) * 1000
        timeout_msg = f"Pipeline timed out after {settings.pipeline_timeout_seconds}s"
        logger.error(
            "task_timeout",
            task_id=task_id,
            timeout_seconds=settings.pipeline_timeout_seconds,
            elapsed_ms=round(elapsed, 2),
        )
        task_latency_ms.observe(elapsed)
        task_completions_total.labels(status="timeout").inc()
        _task_store[task_id].status = TaskStatus.FAILED
        _task_store[task_id].error = timeout_msg
        _task_store[task_id].total_latency_ms = elapsed
        _task_store[task_id].completed_at = datetime.utcnow()
    except Exception as e:
        elapsed = (time.monotonic() - start) * 1000
        logger.error("task_failed", task_id=task_id, error=str(e), elapsed_ms=round(elapsed, 2), exc_info=True)
        task_latency_ms.observe(elapsed)
        task_completions_total.labels(status="failed").inc()
        _task_store[task_id].status = TaskStatus.FAILED
        _task_store[task_id].error = str(e)
        _task_store[task_id].total_latency_ms = elapsed
        _task_store[task_id].completed_at = datetime.utcnow()
    finally:
        active_tasks.dec()
