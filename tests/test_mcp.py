import pytest
import asyncio
from app.mcp_server.registry import ToolRegistry
from app.mcp_server.client import MCPClient
from app.schemas.mcp import MCPTool, MCPToolParameter, MCPToolCall

@pytest.fixture
def registry():
    return ToolRegistry()

@pytest.fixture
def client(registry):
    return MCPClient(registry)

@pytest.mark.asyncio
async def test_register_and_list(registry):
    tool = MCPTool(
        name="test_tool",
        description="a test tool",
        category="test",
        parameters=[
            MCPToolParameter(name="x", type="int", description="input")
        ],
    )

    async def handler(x: int):
        return {"result": x * 2}

    await registry.register(tool, handler)
    tools = await registry.list_tools()
    assert any(t.name == "test_tool" for t in tools)

@pytest.mark.asyncio
async def test_execute_tool(registry):
    tool = MCPTool(
        name="adder",
        description="adds two numbers",
        category="math",
        parameters=[
            MCPToolParameter(name="a", type="float", description="first"),
            MCPToolParameter(name="b", type="float", description="second"),
        ],
    )

    async def handler(a: float, b: float):
        return {"sum": a + b}

    await registry.register(tool, handler)

    call = MCPToolCall(
        tool_name="adder",
        arguments={"a": 3.0, "b": 4.0},
        caller_agent="researcher",
        task_id="test-001",
    )
    result = await registry.execute(call)

    assert result.success is True
    assert result.result["sum"] == 7.0

@pytest.mark.asyncio
async def test_missing_tool_returns_error(registry):
    call = MCPToolCall(
        tool_name="nonexistent_tool",
        arguments={},
        caller_agent="coder",
        task_id="test-002",
    )
    result = await registry.execute(call)
    assert result.success is False
    assert "not found" in result.error

@pytest.mark.asyncio
async def test_discover_by_category(registry):
    for name, cat in [("tool_a", "financial"), ("tool_b", "research"), ("tool_c", "financial")]:
        await registry.register(
            MCPTool(name=name, description="x", category=cat, parameters=[]),
            lambda: {},
        )
    financial = await registry.list_tools(category="financial")
    assert all(t.category == "financial" for t in financial)
    assert len(financial) == 2
