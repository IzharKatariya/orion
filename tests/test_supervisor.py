import pytest
import json
from unittest.mock import AsyncMock, MagicMock, patch
from app.agents.supervisor import SupervisorAgent

@pytest.fixture
def supervisor():
    cache = AsyncMock()
    cache.get = AsyncMock(return_value=None)
    cache.set = AsyncMock()
    tracer = AsyncMock()
    mcp_client = AsyncMock()
    mcp_client.discover_tools = AsyncMock(return_value=[])
    mcp_client.format_tools_for_prompt = MagicMock(return_value="No tools.")
    return SupervisorAgent(cache, tracer, mcp_client, model="gpt-4o")

@pytest.mark.asyncio
async def test_decompose_structure(supervisor):
    plan = {
        "sub_tasks": [
            {"id": 1, "description": "Research Tesla financials",
             "assigned_agent": "researcher", "depends_on": []},
            {"id": 2, "description": "Write DCF model in Python",
             "assigned_agent": "coder", "depends_on": [1]},
        ],
        "synthesis_strategy": "Combine research and code output.",
    }

    with patch.object(
        supervisor.client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_llm:
        mock_llm.return_value = MagicMock(
            choices=[MagicMock(message=MagicMock(content=json.dumps(plan)))]
        )
        result = await supervisor.decompose("task-1", "Analyse Tesla financials")

    assert len(result["sub_tasks"]) == 2
    assert result["sub_tasks"][0]["assigned_agent"] == "researcher"

@pytest.mark.asyncio
async def test_decompose_cache_hit(supervisor):
    cached_plan = {
        "sub_tasks": [{"id": 1, "description": "cached task",
                       "assigned_agent": "researcher", "depends_on": []}],
        "synthesis_strategy": "cached",
    }
    supervisor.cache.get = AsyncMock(return_value={"output": cached_plan})

    result = await supervisor.decompose("task-2", "some task")
    assert result == cached_plan
