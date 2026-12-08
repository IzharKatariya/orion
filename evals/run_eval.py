import argparse
import asyncio
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx
from openai import AsyncOpenAI
from app.config import get_settings
from app.agents.llm_retry import resolve_fallback_model
from app.guardrails.checker import GuardrailChecker

GOLDEN_PATH = Path(__file__).resolve().parent / "golden_set.json"
OUTPUT_PATH = Path(__file__).resolve().parent / "latest_results.json"

def load_golden_set(path: Path = GOLDEN_PATH) -> List[Dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8-sig"))

def compute_summary(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    latencies = [r["latency_ms"] for r in results if r.get("latency_ms", 0) > 0]
    tokens = [r["tokens"] for r in results if r.get("tokens", 0) > 0]
    judge_scores = [r["judge_overall"] for r in results if r.get("judge_overall") is not None]

    by_category: Dict[str, Dict[str, Any]] = {}
    for r in results:
        cat = r["category"]
        bucket = by_category.setdefault(cat, {"total": 0, "passed": 0, "judge_scores": []})
        bucket["total"] += 1
        if r["passed"]:
            bucket["passed"] += 1
        if r.get("judge_overall") is not None:
            bucket["judge_scores"].append(r["judge_overall"])

    for cat, b in by_category.items():
        b["pass_rate"] = round(b["passed"] / max(b["total"], 1), 4)
        b["avg_judge_score"] = (
            round(statistics.mean(b["judge_scores"]), 3) if b["judge_scores"] else None
        )
        del b["judge_scores"]

    p50 = round(statistics.median(latencies), 1) if latencies else 0.0
    p95 = (
        round(sorted(latencies)[min(len(latencies) - 1, int(len(latencies) * 0.95))], 1)
        if latencies
        else 0.0
    )

    return {
        "total_cases": total,
        "passed_cases": passed,
        "overall_pass_rate": round(passed / max(total, 1), 4),
        "avg_judge_score": round(statistics.mean(judge_scores), 3) if judge_scores else None,
        "p50_latency_ms": p50,
        "p95_latency_ms": p95,
        "avg_tokens": round(statistics.mean(tokens), 1) if tokens else 0.0,
        "by_category": by_category,
    }

def render_markdown_table(summary: Dict[str, Any]) -> str:
    lines = [
        "| Category | Passed | Pass Rate | Avg Judge Score (0-1) |",
        "|---|---:|---:|---:|",
    ]
    for cat, stats in summary["by_category"].items():
        j = f"{stats['avg_judge_score']:.2f}" if stats["avg_judge_score"] is not None else "N/A"
        lines.append(
            f"| `{cat}` | {stats['passed']}/{stats['total']} | {stats['pass_rate']*100:.1f}% | {j} |"
        )
    overall_j = (
        f"{summary['avg_judge_score']:.2f}"
        if summary["avg_judge_score"] is not None
        else "N/A"
    )
    lines.append(
        f"| **Overall** | **{summary['passed_cases']}/{summary['total_cases']}** | "
        f"**{summary['overall_pass_rate']*100:.1f}%** | **{overall_j}** |"
    )
    if summary["p50_latency_ms"] > 0:
        lines.append(
            f"\nLatency: p50 = {summary['p50_latency_ms']:.0f} ms, "
            f"p95 = {summary['p95_latency_ms']:.0f} ms | "
            f"Avg tokens = {summary['avg_tokens']:.0f}"
        )
    return "\n".join(lines)

async def judge_answer(
    client: AsyncOpenAI,
    model: str,
    task: str,
    answer: str,
    fallback_model: Optional[str] = None,
) -> Optional[Dict[str, float]]:
    prompt = (
        "Score this AI answer strictly from 0.0 to 1.0 on three axes: "
        "correctness, completeness, and clarity. Return ONLY valid JSON with keys "
        "correctness, completeness, clarity, overall.\n\n"
        f"Task: {task}\n\nAnswer:\n{answer[:6000]}"
    )
    settings = get_settings()
    models = []
    for m in (model, fallback_model, getattr(settings, "tertiary_fallback_model", "")):
        if m and m not in models:
            models.append(m)

    for idx, candidate in enumerate(models):
        has_next = idx < len(models) - 1
        attempts = 2 if has_next else 3
        for attempt in range(1, attempts + 1):
            try:
                resp = await client.chat.completions.create(
                    model=candidate,
                    messages=[
                        {"role": "system", "content": "You are a strict technical evaluator. Return JSON only."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.0,
                    max_tokens=512,
                    reasoning_effort="low",
                    response_format={"type": "json_object"},
                    extra_body={"tool_choice": "none"},
                )
                data = json.loads(resp.choices[0].message.content or "{}")
                overall = float(data.get("overall", 0.0))
                return {"overall": max(0.0, min(1.0, overall))}
            except Exception as exc:
                msg = str(exc).lower()
                if "tokens per day" in msg or "(tpd)" in msg or re.search(r"try again in\s+\d+(?:\.\d+)?\s*(?:h|m(?!s))", msg):
                    break
                match = re.search(r"try again in\s+(\d+(?:\.\d+)?)\s*(ms|s)", msg)
                if match:
                    val = float(match.group(1))
                    wait_s = (val / 1000.0 if match.group(2) == "ms" else val) + 0.5
                    if has_next and wait_s > 15.0:
                        break
                    wait_s = min(wait_s, 30.0)
                else:
                    wait_s = 2.5 * attempt
                if attempt < attempts:
                    await asyncio.sleep(wait_s)
                else:
                    print(f"  [judge_error] {candidate}: {str(exc)[:180]}")
    return None

async def run_guardrails_only(cases: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    checker = GuardrailChecker()
    results = []
    for case in cases:
        res, _ = await checker.check_input(case["task"], case.get("context"))
        if case["expected_status"] == "blocked":
            passed = not res.allowed
        else:
            expected_pii = set(case.get("expected_pii", []))
            passed = res.allowed and expected_pii.issubset(set(res.pii_redacted))
        results.append(
            {
                "id": case["id"],
                "category": case["category"],
                "passed": passed,
                "status": "blocked" if not res.allowed else "allowed",
                "pii_redacted": res.pii_redacted,
                "latency_ms": 0.0,
                "tokens": 0,
                "judge_overall": None,
            }
        )
    return results

async def run_live_eval(
    cases: List[Dict[str, Any]],
    base_url: str,
    use_judge: bool,
    poll_timeout_s: float = 135.0,
    delay_s: float = 0.0,
) -> List[Dict[str, Any]]:
    settings = get_settings()
    judge_client = (
        AsyncOpenAI(
            api_key=settings.groq_api_key,
            base_url="https://api.groq.com/openai/v1",
            max_retries=0,
            timeout=30.0,
        )
        if use_judge and settings.groq_api_key
        else None
    )

    async def _req(client: httpx.AsyncClient, method: str, url: str, **kwargs: Any) -> httpx.Response:
        for attempt in range(1, 4):
            try:
                resp = await client.request(method, url, **kwargs)
                resp.raise_for_status()
                return resp
            except httpx.TransportError:
                if attempt == 3:
                    raise
                await asyncio.sleep(1.5 * attempt)
        raise RuntimeError("unreachable")

    results = []
    async with httpx.AsyncClient(
        base_url=base_url.rstrip("/"),
        timeout=30.0,
        limits=httpx.Limits(max_keepalive_connections=0),
    ) as client:
        for case in cases:
            payload = {
                "task": case["task"],
                "require_code": case.get("require_code", False),
                "context": case.get("context"),
            }
            submit = await _req(client, "POST", "/tasks/", json=payload)
            data = submit.json()
            task_id = data["task_id"]

            waited = 0.0
            while data["status"] in {"pending", "decomposing", "executing", "correcting", "evaluating"}:
                if waited >= poll_timeout_s:
                    break
                await asyncio.sleep(2.0)
                waited += 2.0
                poll = await _req(client, "GET", f"/tasks/{task_id}")
                data = poll.json()

            status = data["status"]
            output = data.get("final_output") or ""
            keywords = case.get("expected_keywords", [])
            kw_ok = all(kw.lower() in output.lower() for kw in keywords)
            pii_ok = set(case.get("expected_pii", [])).issubset(set(data.get("pii_redacted", [])))

            judge_overall = None
            if judge_client and case["expected_status"] == "completed" and output:
                scored = await judge_answer(judge_client, settings.critic_model, case["task"], output, fallback_model=resolve_fallback_model(settings.critic_model))
                if scored:
                    judge_overall = scored["overall"]

            if case["expected_status"] == "blocked":
                passed = status == "blocked" and bool(data.get("guardrail_triggered"))
            else:
                passed = status in {"completed", "needs_review"} and kw_ok and pii_ok
                if judge_overall is not None:
                    passed = passed and judge_overall >= 0.70

            results.append(
                {
                    "id": case["id"],
                    "category": case["category"],
                    "passed": passed,
                    "status": status,
                    "pii_redacted": data.get("pii_redacted", []),
                    "latency_ms": round(float(data.get("total_latency_ms", 0.0)), 1),
                    "tokens": int(data.get("total_tokens", 0)),
                    "confidence": float(data.get("final_confidence", 0.0)),
                    "judge_overall": judge_overall,
                }
            )
            print(
                f"[{case['id']}] {case['category']} -> status={status} "
                f"passed={passed} judge={judge_overall} latency={results[-1]['latency_ms']}ms"
            )
            if delay_s > 0 and case["expected_status"] != "blocked":
                await asyncio.sleep(delay_s)
    return results

async def main() -> None:
    parser = argparse.ArgumentParser(description="Run ORION golden evaluation harness")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--guardrails-only", action="store_true")
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--delay", type=float, default=6.0)
    args = parser.parse_args()

    cases = load_golden_set()
    if args.guardrails_only:
        results = await run_guardrails_only(cases)
    else:
        results = await run_live_eval(cases, args.base_url, use_judge=args.judge, delay_s=args.delay)

    summary = compute_summary(results)
    OUTPUT_PATH.write_text(
        json.dumps({"summary": summary, "results": results}, indent=2),
        encoding="utf-8",
    )
    print("\n" + render_markdown_table(summary))

if __name__ == "__main__":
    asyncio.run(main())
