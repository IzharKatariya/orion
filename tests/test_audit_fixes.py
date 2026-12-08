import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from app.agents.critic import CriticAgent
from app.agents.researcher import ResearcherAgent
from app.graph.nodes import researcher_node
from app.schemas.agent import AgentOutput, AgentRole


@pytest.mark.asyncio
async def test_iteration_gt_1_bypasses_cache_and_injects_critic_feedback():
    cache = MagicMock()
    cache.get = AsyncMock(return_value={"role": "researcher", "output": "stale cached", "confidence": 0.9})
    cache.set = AsyncMock()
    tracer = MagicMock()
    tracer.record = AsyncMock()
    mcp = MagicMock()
    mcp.discover_tools = AsyncMock(return_value=[])
    mcp.format_tools_for_prompt = MagicMock(return_value="")

    rag = MagicMock()
    rag.retrieve = AsyncMock(return_value=[])

    agent = ResearcherAgent(cache, tracer, mcp, rag, model="openai/gpt-oss-20b")

    fake_resp = MagicMock()
    fake_resp.choices = [MagicMock(message=MagicMock(content="<answer>Revised answer</answer><confidence>0.92</confidence>"))]
    fake_resp.usage = MagicMock(total_tokens=120)

    evaluator = MagicMock()
    evaluator.evaluate = AsyncMock(return_value=MagicMock(metrics=MagicMock(overall_score=0.9)))

    critic_out = AgentOutput(
        agent_role=AgentRole.CRITIC,
        task_id="t-1",
        input_prompt="p",
        raw_output="REJECT: missing concrete example.",
        confidence=0.6,
        model_used="openai/gpt-oss-120b",
    )
    state = {
        "task_id": "t-1",
        "original_task": "Explain WACC",
        "context": None,
        "correction_iteration": 2,
        "critic_output": critic_out,
        "total_tokens": 0,
        "total_latency_ms": 0.0,
        "mcp_tools_used": [],
        "all_traces": [],
    }

    with patch("app.agents.base.resilient_chat_completion", new=AsyncMock(return_value=(fake_resp, "openai/gpt-oss-20b"))) as mock_llm:
        new_state = await researcher_node(state, agent, evaluator)

    cache.get.assert_not_called()
    cache.set.assert_not_called()
    sent_messages = mock_llm.call_args.kwargs["messages"]
    assert "PREVIOUS CRITIC FEEDBACK" in sent_messages[1]["content"]
    assert "missing concrete example" in sent_messages[1]["content"]
    assert new_state["researcher_output"].raw_output == "Revised answer"


@pytest.mark.asyncio
async def test_critic_cannot_approve_resolves_to_reject():
    cache = MagicMock()
    cache.get = AsyncMock(return_value=None)
    cache.set = AsyncMock()
    tracer = MagicMock()
    tracer.record = AsyncMock()
    mcp = MagicMock()

    critic = CriticAgent(cache=cache, tracer=tracer, mcp_client=mcp, model="openai/gpt-oss-120b", confidence_threshold=0.75)
    fake_resp = MagicMock()
    fake_resp.choices = [MagicMock(message=MagicMock(content="<answer>Cannot APPROVE this output ? REJECT due to missing steps.</answer><confidence>0.55</confidence>"))]
    fake_resp.usage = MagicMock(total_tokens=80)

    with patch("app.agents.base.resilient_chat_completion", new=AsyncMock(return_value=(fake_resp, "openai/gpt-oss-120b"))):
        out = await critic.execute("t-2", "Explain DCF", {"validator_output": "incomplete", "current_confidence": 0.55})

    assert out.structured_output["decision"] == "REJECT"
    assert out.structured_output["needs_correction"] is True
