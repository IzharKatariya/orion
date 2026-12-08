import pytest
from httpx import AsyncClient, ASGITransport
from unittest.mock import AsyncMock, patch, MagicMock
from app.main import app
from app.schemas.task import TaskStatus

@pytest.mark.asyncio
async def test_root():
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/")
    assert response.status_code == 200
    assert response.json()["system"] == "ORION"

@pytest.mark.asyncio
async def test_submit_returns_202():
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        with patch("app.api.routes.tasks.get_graph") as mock_dep:
            mock_graph = AsyncMock()
            mock_graph.ainvoke = AsyncMock(return_value={
                "status": TaskStatus.COMPLETED,
                "final_output": "Analysis complete.",
                "total_tokens": 800,
                "current_confidence": 0.91,
                "all_traces": [],
            })
            mock_dep.return_value = lambda: mock_graph
            response = await client.post("/tasks/", json={
                "task": "Analyse Tesla financials and write a DCF model in Python",
                "require_code": True,
            })

    assert response.status_code == 202
    assert response.json()["status"] == TaskStatus.PENDING
    assert "task_id" in response.json()
