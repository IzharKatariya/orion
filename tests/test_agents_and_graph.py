import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.agents.researcher import ResearcherAgent
from app.agents.coder import CoderAgent
from app.agents.validator import ValidatorAgent
from app.agents.critic import CriticAgent
from app.agents.supervisor import SupervisorAgent
from app.evaluation.trulens_eval import TruLensEvaluator
from app.graph.builder import build_graph
from app.mcp_server.registry import ToolRegistry
from app.mcp_server.client import MCPClient
from app.schemas.agent import AgentRole
from app.schemas.mcp import MCPTool, MCPToolParameter
from app.schemas.task import TaskStatus

def _mock_llm_response(content: str, tokens: int = 120):
    return MagicMock(
        choices=[MagicMock(message=MagicMock(content=content))],
        usage=MagicMock(total_tokens=tokens),
    )

def _mock_deps():
    cache = AsyncMock()
    cache.get = AsyncMock(return_value=None)
    cache.set = AsyncMock()
    tracer = AsyncMock()
    tracer.record = AsyncMock()
    mcp_client = AsyncMock()
    mcp_client.discover_tools = AsyncMock(return_value=[])
    mcp_client.format_tools_for_prompt = MagicMock(return_value="No tools.")
    return cache, tracer, mcp_client

def _initial_state(require_code: bool = True, max_loops: int = 3):
    return {
        "task_id": "test-task-e2e",
        "original_task": "Explain DCF valuation and write a Python DCF function",
        "context": None,
        "sub_tasks": [],
        "current_sub_task_index": 0,
        "researcher_output": None,
        "coder_output": None,
        "validator_output": None,
        "critic_output": None,
        "correction_iteration": 1,
        "max_loops": max_loops,
        "needs_correction": False,
        "current_confidence": 0.0,
        "confidence_threshold": 0.75,
        "final_output": None,
        "status": TaskStatus.PENDING,
        "error": None,
        "escalated": False,
        "escalation_reason": None,
        "all_traces": [],
        "total_tokens": 0,
        "total_latency_ms": 0.0,
        "require_code": require_code,
        "evaluation_complete": False,
        "mcp_tools_used": [],
    }

@pytest.mark.asyncio
async def test_researcher_agent_independent():
    cache, tracer, mcp_client = _mock_deps()
    retriever = AsyncMock()
    retriever.retrieve = AsyncMock(return_value=["DCF discounts future cash flows by WACC."])
    agent = ResearcherAgent(cache, tracer, mcp_client, retriever, model="qwen/qwen3.8-27b")

    raw = (
        "<thought>Need financial context</thought>"
        "<action>CALL_TOOL:dcf_valuation(cash_flows=[100, 110])</action>"
        "<observation>Computed DCF baseline</observation>"
        "<answer>DCF estimates intrinsic value from discounted free cash flows.</answer>"
        "<confidence>0.88</confidence>"
    )
    with patch.object(
        agent.client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_llm:
        mock_llm.return_value = _mock_llm_response(raw, tokens=200)
        out = await agent.execute("t-res", "What is DCF valuation?")

    assert out.agent_role == AgentRole.RESEARCHER
    assert out.confidence == pytest.approx(0.88)
    assert out.mcp_tools_called == ["dcf_valuation"]
    retriever.retrieve.assert_awaited_once()
    assert mcp_client.discover_tools.await_count == 2

@pytest.mark.asyncio
async def test_coder_agent_valid_and_invalid_syntax():
    cache, tracer, mcp_client = _mock_deps()
    agent = CoderAgent(cache, tracer, mcp_client, model="qwen/qwen3.8-27b")

    valid_raw = (
        "<thought>Write clean DCF helper</thought>"
        "<action>CALL_TOOL:lint_code(code='...')</action>"
        "<observation>Lint passed</observation>"
        "<answer><code>def dcf(fcf: float, r: float) -> float:\n    return fcf / (1 + r)\n</code></answer>"
        "<confidence>0.90</confidence>"
    )
    with patch.object(
        agent.client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_llm:
        mock_llm.return_value = _mock_llm_response(valid_raw)
        valid_out = await agent.execute("t-code-ok", "Write a DCF function")

    assert valid_out.confidence == pytest.approx(0.90)
    assert valid_out.mcp_tools_called == ["lint_code"]

    invalid_raw = (
        "<thought>Write code</thought>"
        "<answer><code>def broken(:\n    return 1\n</code></answer>"
        "<confidence>0.80</confidence>"
    )
    with patch.object(
        agent.client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_llm:
        mock_llm.return_value = _mock_llm_response(invalid_raw)
        bad_out = await agent.execute("t-code-bad", "Write a DCF function")

    assert bad_out.confidence == pytest.approx(0.60)

@pytest.mark.asyncio
async def test_validator_agent_independent():
    cache, tracer, mcp_client = _mock_deps()
    agent = ValidatorAgent(cache, tracer, mcp_client, model="qwen/qwen3.8-27b")

    raw = (
        "<thought>Check completeness</thought>"
        "<answer>Output covers DCF formula and valid Python implementation.</answer>"
        "<confidence>0.86</confidence>"
    )
    with patch.object(
        agent.client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_llm:
        mock_llm.return_value = _mock_llm_response(raw)
        out = await agent.execute(
            "t-val",
            "Validate DCF",
            context={"researcher_output": "DCF explanation", "coder_output": "def dcf(): pass"},
        )

    assert out.agent_role == AgentRole.VALIDATOR
    assert out.confidence == pytest.approx(0.86)

@pytest.mark.asyncio
async def test_critic_agent_approve_and_reject():
    cache, tracer, mcp_client = _mock_deps()
    agent = CriticAgent(cache, tracer, mcp_client, model="qwen/qwen3.8-27b", confidence_threshold=0.75)

    approve_raw = "<thought>Solid</thought><answer>APPROVE: accurate and complete.</answer><confidence>0.92</confidence>"
    reject_raw = "<thought>Missing WACC</thought><answer>REJECT: add WACC calculation steps.</answer><confidence>0.55</confidence>"

    with patch.object(
        agent.client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_llm:
        mock_llm.return_value = _mock_llm_response(approve_raw)
        approved = await agent.execute("t-c1", "DCF", context={"current_confidence": 0.9})

    assert approved.structured_output["decision"] == "APPROVE"
    assert approved.structured_output["needs_correction"] is False

    with patch.object(
        agent.client.chat.completions, "create", new_callable=AsyncMock
    ) as mock_llm:
        mock_llm.return_value = _mock_llm_response(reject_raw)
        rejected = await agent.execute("t-c2", "DCF", context={"current_confidence": 0.5})

    assert rejected.structured_output["decision"] == "REJECT"
    assert rejected.structured_output["needs_correction"] is True

@pytest.mark.asyncio
async def test_mcp_client_parallel_execution():
    registry = ToolRegistry()
    client = MCPClient(registry)

    async def double_handler(x: int):
        return {"out": x * 2}

    async def square_handler(x: int):
        return {"out": x * x}

    await registry.register(
        MCPTool(
            name="double",
            description="doubles x",
            category="code",
            parameters=[MCPToolParameter(name="x", type="int", description="val")],
        ),
        double_handler,
    )
    await registry.register(
        MCPTool(
            name="square",
            description="squares x",
            category="code",
            parameters=[MCPToolParameter(name="x", type="int", description="val")],
        ),
        square_handler,
    )

    results = await client.call_tools_parallel(
        [
            {"tool_name": "double", "arguments": {"x": 5}},
            {"tool_name": "square", "arguments": {"x": 5}},
        ],
        caller_agent="coder",
        task_id="t-mcp-par",
    )

    assert all(r.success for r in results)
    assert [r.result["out"] for r in results] == [10, 25]

@pytest.mark.asyncio
async def test_graph_end_to_end_handoff_and_mcp_tracking():
    cache, tracer, mcp_client = _mock_deps()
    retriever = AsyncMock()
    retriever.retrieve = AsyncMock(return_value=["Free cash flow discounted by WACC."])

    supervisor = SupervisorAgent(cache, tracer, mcp_client, model="qwen/qwen3.8-27b")
    researcher = ResearcherAgent(cache, tracer, mcp_client, retriever, model="qwen/qwen3.8-27b")
    coder = CoderAgent(cache, tracer, mcp_client, model="qwen/qwen3.8-27b")
    validator = ValidatorAgent(cache, tracer, mcp_client, model="qwen/qwen3.8-27b")
    critic = CriticAgent(cache, tracer, mcp_client, model="qwen/qwen3.8-27b", confidence_threshold=0.75)
    evaluator = TruLensEvaluator()
    evaluator.initialize()

    graph = build_graph(supervisor, researcher, coder, validator, critic, evaluator)

    plan_json = json.dumps({
        "sub_tasks": [
            {"id": 1, "description": "Research DCF methodology", "assigned_agent": "researcher", "depends_on": []},
            {"id": 2, "description": "Implement Python DCF function", "assigned_agent": "coder", "depends_on": [1]},
        ],
        "synthesis_strategy": "Combine explanation and code.",
    })
    research_raw = (
        "<thought>Researching DCF</thought>"
        "<action>CALL_TOOL:dcf_valuation(fcf=100)</action>"
        "<observation>Done</observation>"
        "<answer>RESEARCH_PAYLOAD: DCF discounts projected free cash flows using WACC.</answer>"
        "<confidence>0.85</confidence>"
    )
    code_raw = (
        "<thought>Writing code</thought>"
        "<action>CALL_TOOL:lint_code(code='def dcf(): pass')</action>"
        "<observation>Clean</observation>"
        "<answer><code>def dcf(fcf: float, wacc: float) -> float:\n    return fcf / (1 + wacc)\n</code></answer>"
        "<confidence>0.90</confidence>"
    )
    validator_raw = "<thought>Checking</thought><answer>Research and Python code are both valid.</answer><confidence>0.89</confidence>"
    critic_raw = "<thought>High quality</thought><answer>APPROVE: ready for synthesis.</answer><confidence>0.92</confidence>"

    with patch.object(supervisor.client.chat.completions, "create", new_callable=AsyncMock) as sup_llm, \
         patch.object(researcher.client.chat.completions, "create", new_callable=AsyncMock) as res_llm, \
         patch.object(coder.client.chat.completions, "create", new_callable=AsyncMock) as cod_llm, \
         patch.object(validator.client.chat.completions, "create", new_callable=AsyncMock) as val_llm, \
         patch.object(critic.client.chat.completions, "create", new_callable=AsyncMock) as cri_llm:
        sup_llm.side_effect = [
            _mock_llm_response(plan_json, tokens=100),
            _mock_llm_response("Final synthesized DCF explanation and Python code.", tokens=150),
        ]
        res_llm.return_value = _mock_llm_response(research_raw, tokens=110)
        cod_llm.return_value = _mock_llm_response(code_raw, tokens=130)
        val_llm.return_value = _mock_llm_response(validator_raw, tokens=90)
        cri_llm.return_value = _mock_llm_response(critic_raw, tokens=80)

        final = await graph.ainvoke(_initial_state(require_code=True))

        coder_prompt = cod_llm.call_args.kwargs["messages"][1]["content"]
        assert "RESEARCH_PAYLOAD" in coder_prompt

    assert final["status"] == TaskStatus.COMPLETED
    assert final["evaluation_complete"] is True
    assert "Final synthesized DCF" in final["final_output"]
    assert len(final["sub_tasks"]) == 2
    assert len(final["all_traces"]) == 4
    assert final["mcp_tools_used"] == ["dcf_valuation", "lint_code"]
    assert final["total_tokens"] == 100 + 110 + 130 + 90 + 80 + 150

@pytest.mark.asyncio
async def test_self_correction_loop_triggers_and_recovers():
    cache, tracer, mcp_client = _mock_deps()
    retriever = AsyncMock()
    retriever.retrieve = AsyncMock(return_value=[])

    supervisor = SupervisorAgent(cache, tracer, mcp_client, model="qwen/qwen3.8-27b")
    researcher = ResearcherAgent(cache, tracer, mcp_client, retriever, model="qwen/qwen3.8-27b")
    coder = CoderAgent(cache, tracer, mcp_client, model="qwen/qwen3.8-27b")
    validator = ValidatorAgent(cache, tracer, mcp_client, model="qwen/qwen3.8-27b")
    critic = CriticAgent(cache, tracer, mcp_client, model="qwen/qwen3.8-27b", confidence_threshold=0.75)
    evaluator = TruLensEvaluator()
    evaluator.initialize()

    graph = build_graph(supervisor, researcher, coder, validator, critic, evaluator)

    plan_json = json.dumps({"sub_tasks": [{"id": 1, "description": "Explain DCF", "assigned_agent": "researcher", "depends_on": []}], "synthesis_strategy": "Summarize"})
    res_raw = "<thought>Draft</thought><answer>DCF discounts future cash flows.</answer><confidence>0.80</confidence>"
    val_raw = "<thought>Check</thought><answer>Needs terminal value detail.</answer><confidence>0.65</confidence>"
    critic_reject = "<thought>Too thin</thought><answer>REJECT: include terminal value formula.</answer><confidence>0.55</confidence>"
    critic_approve = "<thought>Now complete</thought><answer>APPROVE: complete explanation.</answer><confidence>0.91</confidence>"

    with patch.object(supervisor.client.chat.completions, "create", new_callable=AsyncMock) as sup_llm, \
         patch.object(researcher.client.chat.completions, "create", new_callable=AsyncMock) as res_llm, \
         patch.object(validator.client.chat.completions, "create", new_callable=AsyncMock) as val_llm, \
         patch.object(critic.client.chat.completions, "create", new_callable=AsyncMock) as cri_llm:
        sup_llm.side_effect = [
            _mock_llm_response(plan_json),
            _mock_llm_response("Synthesized answer after correction."),
        ]
        res_llm.return_value = _mock_llm_response(res_raw)
        val_llm.return_value = _mock_llm_response(val_raw)
        cri_llm.side_effect = [
            _mock_llm_response(critic_reject),
            _mock_llm_response(critic_approve),
        ]

        final = await graph.ainvoke(_initial_state(require_code=False, max_loops=3))

    assert final["correction_iteration"] == 2
    assert res_llm.await_count == 2
    assert cri_llm.await_count == 2
    assert final["status"] == TaskStatus.COMPLETED
    assert final["final_output"] == "Synthesized answer after correction."

@pytest.mark.asyncio
async def test_self_correction_respects_max_loops_cap():
    cache, tracer, mcp_client = _mock_deps()
    retriever = AsyncMock()
    retriever.retrieve = AsyncMock(return_value=[])

    supervisor = SupervisorAgent(cache, tracer, mcp_client, model="qwen/qwen3.8-27b")
    researcher = ResearcherAgent(cache, tracer, mcp_client, retriever, model="qwen/qwen3.8-27b")
    coder = CoderAgent(cache, tracer, mcp_client, model="qwen/qwen3.8-27b")
    validator = ValidatorAgent(cache, tracer, mcp_client, model="qwen/qwen3.8-27b")
    critic = CriticAgent(cache, tracer, mcp_client, model="qwen/qwen3.8-27b", confidence_threshold=0.75)
    evaluator = TruLensEvaluator()
    evaluator.initialize()

    graph = build_graph(supervisor, researcher, coder, validator, critic, evaluator)

    plan_json = json.dumps({"sub_tasks": [{"id": 1, "description": "Explain DCF", "assigned_agent": "researcher", "depends_on": []}], "synthesis_strategy": "Summarize"})
    res_raw = "<thought>Draft</thought><answer>Short draft.</answer><confidence>0.60</confidence>"
    val_raw = "<thought>Check</thought><answer>Incomplete.</answer><confidence>0.55</confidence>"
    critic_reject = "<thought>Still weak</thought><answer>REJECT: missing details.</answer><confidence>0.40</confidence>"

    with patch.object(supervisor.client.chat.completions, "create", new_callable=AsyncMock) as sup_llm, \
         patch.object(researcher.client.chat.completions, "create", new_callable=AsyncMock) as res_llm, \
         patch.object(validator.client.chat.completions, "create", new_callable=AsyncMock) as val_llm, \
         patch.object(critic.client.chat.completions, "create", new_callable=AsyncMock) as cri_llm:
        sup_llm.side_effect = [
            _mock_llm_response(plan_json),
            _mock_llm_response("Best-effort synthesized answer after max loops."),
        ]
        res_llm.return_value = _mock_llm_response(res_raw)
        val_llm.return_value = _mock_llm_response(val_raw)
        cri_llm.return_value = _mock_llm_response(critic_reject)

        final = await graph.ainvoke(_initial_state(require_code=False, max_loops=2))

    assert final["correction_iteration"] == 2
    assert cri_llm.await_count == 2
    assert final["status"] == TaskStatus.NEEDS_REVIEW
    assert final["escalated"] is True
    assert "max_loops=2" in (final["escalation_reason"] or "")
    assert final["final_output"] == "Best-effort synthesized answer after max loops."
