import asyncio
from app.mcp_server.registry import ToolRegistry
from app.mcp_server.tools.financial import (
    dcf_valuation, ratio_analysis, risk_scoring, market_data_fetch
)
from app.mcp_server.tools.research import (
    web_search, doc_summariser, entity_extractor
)
from app.mcp_server.tools.code_tools import (
    run_python_snippet, lint_code, explain_traceback
)
from app.schemas.mcp import MCPTool, MCPToolParameter
import structlog

logger = structlog.get_logger()

registry = ToolRegistry()

async def initialise_mcp_server() -> ToolRegistry:

    await registry.register(
        MCPTool(
            name="dcf_valuation",
            description="DCF valuation using free cash flows, discount rate, "
                        "terminal growth rate. Returns enterprise value and "
                        "intrinsic value per share.",
            category="financial",
            parameters=[
                MCPToolParameter(name="free_cash_flows", type="list[float]",
                                 description="List of projected FCFs"),
                MCPToolParameter(name="discount_rate", type="float",
                                 description="WACC or required return rate"),
                MCPToolParameter(name="terminal_growth_rate", type="float",
                                 description="Long-term growth rate"),
                MCPToolParameter(name="shares_outstanding", type="float",
                                 description="Total shares outstanding"),
            ],
        ),
        dcf_valuation,
    )

    await registry.register(
        MCPTool(
            name="ratio_analysis",
            description="Computes standard financial ratios: margins, ROA, "
                        "ROE, leverage, liquidity.",
            category="financial",
            parameters=[
                MCPToolParameter(name="revenue", type="float", description="Total revenue"),
                MCPToolParameter(name="gross_profit", type="float", description="Gross profit"),
                MCPToolParameter(name="operating_income", type="float",
                                 description="Operating income"),
                MCPToolParameter(name="net_income", type="float", description="Net income"),
                MCPToolParameter(name="total_assets", type="float", description="Total assets"),
                MCPToolParameter(name="total_equity", type="float",
                                 description="Total shareholders equity"),
                MCPToolParameter(name="total_debt", type="float", description="Total debt"),
                MCPToolParameter(name="current_assets", type="float",
                                 description="Current assets"),
                MCPToolParameter(name="current_liabilities", type="float",
                                 description="Current liabilities"),
            ],
        ),
        ratio_analysis,
    )

    await registry.register(
        MCPTool(
            name="risk_scoring",
            description="Composite risk score from leverage, liquidity, "
                        "profitability, growth, and market beta.",
            category="financial",
            parameters=[
                MCPToolParameter(name="debt_to_equity", type="float",
                                 description="D/E ratio"),
                MCPToolParameter(name="current_ratio", type="float",
                                 description="Current ratio"),
                MCPToolParameter(name="operating_margin", type="float",
                                 description="Operating margin"),
                MCPToolParameter(name="revenue_growth_rate", type="float",
                                 description="YoY revenue growth"),
                MCPToolParameter(name="market_volatility_beta", type="float",
                                 description="Market beta"),
            ],
        ),
        risk_scoring,
    )

    await registry.register(
        MCPTool(
            name="market_data_fetch",
            description="Fetches market data for a ticker symbol.",
            category="financial",
            parameters=[
                MCPToolParameter(name="ticker", type="str",
                                 description="Stock ticker symbol e.g. TSLA"),
            ],
        ),
        market_data_fetch,
    )

    await registry.register(
        MCPTool(
            name="web_search",
            description="Searches the web and returns top results with snippets.",
            category="research",
            parameters=[
                MCPToolParameter(name="query", type="str",
                                 description="Search query"),
                MCPToolParameter(name="max_results", type="int",
                                 description="Max results to return",
                                 required=False),
            ],
        ),
        web_search,
    )

    await registry.register(
        MCPTool(
            name="doc_summariser",
            description="Extractive summary of long text. Fast, no LLM needed.",
            category="research",
            parameters=[
                MCPToolParameter(name="text", type="str",
                                 description="Text to summarise"),
                MCPToolParameter(name="max_summary_length", type="int",
                                 description="Max chars in summary",
                                 required=False),
            ],
        ),
        doc_summariser,
    )

    await registry.register(
        MCPTool(
            name="entity_extractor",
            description="Extracts companies, monetary values, dates, percentages "
                        "from financial text.",
            category="research",
            parameters=[
                MCPToolParameter(name="text", type="str",
                                 description="Text to extract entities from"),
            ],
        ),
        entity_extractor,
    )

    await registry.register(
        MCPTool(
            name="run_python_snippet",
            description="Executes a Python snippet in a restricted sandbox "
                        "and returns stdout.",
            category="code",
            parameters=[
                MCPToolParameter(name="code", type="str",
                                 description="Python code to execute"),
                MCPToolParameter(name="timeout_seconds", type="int",
                                 description="Execution timeout",
                                 required=False),
            ],
        ),
        run_python_snippet,
    )

    await registry.register(
        MCPTool(
            name="lint_code",
            description="AST-based linting — catches syntax errors and "
                        "common Python mistakes.",
            category="code",
            parameters=[
                MCPToolParameter(name="code", type="str",
                                 description="Python code to lint"),
            ],
        ),
        lint_code,
    )

    await registry.register(
        MCPTool(
            name="explain_traceback",
            description="Parses a Python traceback and returns structured "
                        "error info plus a fix suggestion.",
            category="code",
            parameters=[
                MCPToolParameter(name="traceback_text", type="str",
                                 description="Full traceback string"),
            ],
        ),
        explain_traceback,
    )

    logger.info("mcp_server_ready", tool_count=registry.tool_count)
    return registry
