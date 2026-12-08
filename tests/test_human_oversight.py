from types import SimpleNamespace
from unittest.mock import AsyncMock
import pytest
from httpx import AsyncClient, ASGITransport

from app.api.routes import tasks as tasks_route
from app.dependencies import get_cache
from app.graph.nodes import synthesize_node
from app.main import app
from app.schemas.agent import AgentOutput, AgentRole
from app.schemas.task import TaskRequest, TaskResponse, TaskStatus

@pytest.mark.asyncio
async def test_low_critic_confidence_escalates_in_synthesize_node():
    supervisor = AsyncMock()
    supervisor.synthesize = AsyncMock(return_value="Tentative answer.")

    low_conf_critic = AgentOutput(
        agent_role=AgentRole.CRITIC,
        task_id="t-low-conf",
        input_prompt="Check draft",
        raw_output="APPROVE with caveats",
        confidence=0.61,
        structured_output={"decision": "APPROVE", "needs_correction": False},
    )
    state = {
        "task_id": "t-low-conf",
        "original_task": "Analyze ambiguous market data",
        "researcher_output": None,
        "coder_output": None,
        "validator_output": None,
        "critic_output": low_conf_critic,
        "correction_iteration": 1,
        "max_loops": 3,
        "needs_correction": False,
        "current_confidence": 0.61,
        "confidence_threshold": 0.75,
        "final_output": None,
        "status": TaskStatus.EXECUTING,
        "error": None,
        "escalated": False,
        "escalation_reason": None,
        "evaluation_complete": False,
    }

    out = await synthesize_node(state, supervisor)
    assert out["status"] == TaskStatus.NEEDS_REVIEW
    assert out["escalated"] is True
    assert "below threshold" in (out["escalation_reason"] or "")

@pytest.mark.asyncio
async def test_needs_review_queue_lists_escalated_tasks():
    class EscalatingGraph:
        async def ainvoke(self, state):
            return {
                **state,
                "status": TaskStatus.NEEDS_REVIEW,
                "final_output": "Needs human check.",
                "escalated": True,
                "escalation_reason": "Critic rejected after max_loops=2",
                "correction_iteration": 2,
                "current_confidence": 0.45,
                "total_tokens": 180,
            }

    task_id = "escalated-task-1"
    tasks_route._task_store[task_id] = TaskResponse(task_id=task_id, status=TaskStatus.PENDING)
    await tasks_route._run(
        task_id,
        TaskRequest(task="Produce an audit memo from incomplete inputs", max_loops=2),
        EscalatingGraph(),
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        resp = await ac.get("/tasks/needs-review")

    assert resp.status_code == 200
    items = resp.json()
    matched = [item for item in items if item["task_id"] == task_id]
    assert len(matched) == 1
    assert matched[0]["status"] == TaskStatus.NEEDS_REVIEW.value
    assert matched[0]["escalated"] is True
    assert matched[0]["correction_iterations"] == 2

@pytest.mark.asyncio
async def test_feedback_endpoint_persists_to_redis_and_attaches_to_task():
    task_id = "fb-task-redis"
    tasks_route._task_store[task_id] = TaskResponse(
        task_id=task_id,
        status=TaskStatus.COMPLETED,
        final_output="DCF answer.",
        final_confidence=0.91,
    )

    fake_redis = SimpleNamespace(set=AsyncMock(), lpush=AsyncMock())
    fake_cache = SimpleNamespace(redis=fake_redis)
    app.dependency_overrides[get_cache] = lambda: fake_cache

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            fb_resp = await ac.post(
                f"/tasks/{task_id}/feedback",
                json={"rating": "up", "comment": "Accurate terminal value formula"},
            )
            task_resp = await ac.get(f"/tasks/{task_id}")
            list_resp = await ac.get("/tasks/feedback")
    finally:
        app.dependency_overrides.pop(get_cache, None)

    assert fb_resp.status_code == 200
    fb_data = fb_resp.json()
    assert fb_data["persisted_to"] == "redis"
    assert fb_data["rating"] == "up"
    fake_redis.set.assert_awaited_once()
    fake_redis.lpush.assert_awaited_once()

    assert task_resp.status_code == 200
    assert task_resp.json()["feedback"]["rating"] == "up"
    assert any(item["task_id"] == task_id for item in list_resp.json())

@pytest.mark.asyncio
async def test_feedback_falls_back_to_memory_when_redis_unavailable():
    task_id = "fb-task-mem"
    tasks_route._task_store[task_id] = TaskResponse(
        task_id=task_id,
        status=TaskStatus.NEEDS_REVIEW,
        escalated=True,
    )

    app.dependency_overrides[get_cache] = lambda: SimpleNamespace(redis=None)
    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            resp = await ac.post(
                f"/tasks/{task_id}/feedback",
                json={"rating": "down", "comment": "Missed WACC sensitivity table"},
            )
    finally:
        app.dependency_overrides.pop(get_cache, None)

    assert resp.status_code == 200
    assert resp.json()["persisted_to"] == "memory"
    assert resp.json()["rating"] == "down"

@pytest.mark.asyncio
async def test_feedback_validation_and_404():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        not_found = await ac.post("/tasks/nonexistent-id/feedback", json={"rating": "up"})
        bad_rating = await ac.post("/tasks/nonexistent-id/feedback", json={"rating": "maybe"})

    assert not_found.status_code == 404
    assert bad_rating.status_code == 422
