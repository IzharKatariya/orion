import pytest
from httpx import AsyncClient, ASGITransport

from app.main import app
from evals.run_eval import (
    compute_summary,
    load_golden_set,
    render_markdown_table,
    run_guardrails_only,
)

@pytest.mark.asyncio
async def test_ui_route_serves_html_console():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        root_resp = await ac.get("/")
        ui_resp = await ac.get("/ui")

    assert root_resp.status_code == 200
    assert root_resp.json()["ui"] == "/ui"

    assert ui_resp.status_code == 200
    assert "text/html" in ui_resp.headers["content-type"]
    body = ui_resp.text
    assert "ORION" in body
    assert "Execution Timeline" in body
    assert "/tasks/" in body
    assert "/feedback" in body

def test_golden_set_covers_all_four_categories():
    cases = load_golden_set()
    assert len(cases) == 16
    categories = {c["category"] for c in cases}
    assert categories == {"analysis", "code", "pii_redaction", "guardrail_injection"}

@pytest.mark.asyncio
async def test_offline_guardrail_eval_passes_100_percent():
    cases = load_golden_set()
    results = await run_guardrails_only(cases)
    summary = compute_summary(results)

    assert summary["total_cases"] == 16
    assert summary["passed_cases"] == 16
    assert summary["overall_pass_rate"] == 1.0

    md = render_markdown_table(summary)
    assert "| `guardrail_injection` | 4/4 | 100.0%" in md
    assert "| `pii_redaction` | 3/3 | 100.0%" in md
