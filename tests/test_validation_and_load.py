import asyncio
import pytest
from httpx import AsyncClient, ASGITransport
from pydantic import ValidationError
from unittest.mock import AsyncMock

from app.main import app
from app.dependencies import get_graph
from app.schemas.agent import AgentOutput, AgentRole
from app.schemas.task import TaskRequest, TaskStatus

def test_pydantic_schema_validation():
    req = TaskRequest(task="Explain DCF valuation and WACC in detail", max_loops=3, require_code=False)
    assert req.max_loops == 3

    with pytest.raises(ValidationError):
        TaskRequest(task="too short")

    with pytest.raises(ValidationError):
        TaskRequest(task="Valid length task prompt here", max_loops=0)

    with pytest.raises(ValidationError):
        TaskRequest(task="Valid length task prompt here", max_loops=6)

    with pytest.raises(ValidationError):
        AgentOutput(
            agent_role=AgentRole.RESEARCHER,
            task_id="t-1",
            input_prompt="prompt",
            raw_output="answer",
            confidence=1.5,
        )

@pytest.mark.asyncio
async def test_api_rejects_invalid_payloads_with_422():
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        r_short = await client.post("/tasks/", json={"task": "short"})
        r_missing = await client.post("/tasks/", json={})
        r_loops = await client.post(
            "/tasks/",
            json={"task": "Valid task prompt of sufficient length", "max_loops": 10},
        )

    assert r_short.status_code == 422
    assert r_missing.status_code == 422
    assert r_loops.status_code == 422

@pytest.mark.asyncio
async def test_concurrent_async_task_submissions():
    mock_graph = AsyncMock()
    mock_graph.ainvoke = AsyncMock(return_value={
        "status": TaskStatus.COMPLETED,
        "final_output": "Concurrent analysis complete.",
        "total_tokens": 500,
        "current_confidence": 0.90,
        "all_traces": [],
    })
    app.dependency_overrides[get_graph] = lambda: mock_graph

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            responses = await asyncio.gather(*[
                client.post(
                    "/tasks/",
                    json={
                        "task": f"Concurrent DCF analysis request number {i}",
                        "require_code": False,
                    },
                )
                for i in range(15)
            ])

            assert all(r.status_code == 202 for r in responses)
            task_ids = [r.json()["task_id"] for r in responses]
            assert len(set(task_ids)) == 15

            gets = await asyncio.gather(*[
                client.get(f"/tasks/{tid}") for tid in task_ids
            ])
            assert all(g.status_code == 200 for g in gets)
    finally:
        app.dependency_overrides.clear()
