import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
import httpx
import pytest
from openai import AuthenticationError, NotFoundError, RateLimitError

from app.agents.llm_retry import resilient_chat_completion, resolve_fallback_model
from app.api.routes import tasks as tasks_route
from app.schemas.task import TaskRequest, TaskResponse, TaskStatus

def _http_resp(status_code: int) -> httpx.Response:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return httpx.Response(status_code=status_code, request=req)

def _ok_completion(content: str = "ok"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(total_tokens=42),
    )

def _mock_client(side_effect):
    create = AsyncMock(side_effect=side_effect)
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), create

@pytest.mark.asyncio
async def test_retries_on_rate_limit_and_succeeds():
    rate_err = RateLimitError("429", response=_http_resp(429), body=None)
    client, create = _mock_client([rate_err, _ok_completion("recovered")])

    resp, model_used = await resilient_chat_completion(
        client=client,
        primary_model="openai/gpt-oss-120b",
        fallback_model="openai/gpt-oss-20b",
        role="coder",
        task_id="t-1",
        max_retries=3,
        base_delay=0.0,
        max_delay=0.0,
        messages=[{"role": "user", "content": "hi"}],
    )

    assert resp.choices[0].message.content == "recovered"
    assert model_used == "openai/gpt-oss-120b"
    assert create.call_count == 2

@pytest.mark.asyncio
async def test_falls_back_after_primary_exhausts_retries():
    rate_err = RateLimitError("429", response=_http_resp(429), body=None)
    client, create = _mock_client([rate_err, rate_err, _ok_completion("from-fallback")])

    resp, model_used = await resilient_chat_completion(
        client=client,
        primary_model="openai/gpt-oss-120b",
        fallback_model="openai/gpt-oss-20b",
        role="supervisor",
        task_id="t-2",
        max_retries=2,
        base_delay=0.0,
        max_delay=0.0,
        messages=[{"role": "user", "content": "hi"}],
    )

    assert resp.choices[0].message.content == "from-fallback"
    assert model_used == "openai/gpt-oss-20b"
    assert create.call_count == 3
    assert create.call_args_list[0].kwargs["model"] == "openai/gpt-oss-120b"
    assert create.call_args_list[2].kwargs["model"] == "openai/gpt-oss-20b"

@pytest.mark.asyncio
async def test_timeout_triggers_retry_and_fallback():
    async def slow_then_fast(model, **kwargs):
        if model == "openai/gpt-oss-120b":
            await asyncio.sleep(0.2)
        return _ok_completion("fast-fallback")

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(side_effect=slow_then_fast)))
    )

    resp, model_used = await resilient_chat_completion(
        client=client,
        primary_model="openai/gpt-oss-120b",
        fallback_model="openai/gpt-oss-20b",
        role="critic",
        task_id="t-3",
        timeout_seconds=0.03,
        max_retries=2,
        base_delay=0.0,
        max_delay=0.0,
        messages=[{"role": "user", "content": "hi"}],
    )

    assert resp.choices[0].message.content == "fast-fallback"
    assert model_used == "openai/gpt-oss-20b"

@pytest.mark.asyncio
async def test_not_found_immediately_falls_back_without_retrying_primary():
    not_found = NotFoundError("model not found", response=_http_resp(404), body=None)
    client, create = _mock_client([not_found, _ok_completion("fallback-ok")])

    resp, model_used = await resilient_chat_completion(
        client=client,
        primary_model="deprecated/model",
        fallback_model="openai/gpt-oss-20b",
        role="researcher",
        task_id="t-4",
        max_retries=3,
        base_delay=0.0,
        max_delay=0.0,
        messages=[{"role": "user", "content": "hi"}],
    )

    assert model_used == "openai/gpt-oss-20b"
    assert create.call_count == 2

@pytest.mark.asyncio
async def test_auth_error_fails_fast_without_retry_or_fallback():
    auth_err = AuthenticationError("invalid key", response=_http_resp(401), body=None)
    client, create = _mock_client([auth_err])

    with pytest.raises(AuthenticationError):
        await resilient_chat_completion(
            client=client,
            primary_model="openai/gpt-oss-120b",
            fallback_model="openai/gpt-oss-20b",
            role="coder",
            task_id="t-5",
            max_retries=3,
            base_delay=0.0,
            max_delay=0.0,
            messages=[{"role": "user", "content": "hi"}],
        )

    assert create.call_count == 1

def test_cross_fallback_resolution():
    assert resolve_fallback_model("openai/gpt-oss-120b") == "openai/gpt-oss-20b"
    assert resolve_fallback_model("openai/gpt-oss-20b") == "openai/gpt-oss-120b"

@pytest.mark.asyncio
async def test_pipeline_timeout_marks_task_failed(monkeypatch):
    class HangingGraph:
        async def ainvoke(self, state):
            await asyncio.sleep(0.2)
            return state

    monkeypatch.setattr(tasks_route.settings, "pipeline_timeout_seconds", 0.03)
    task_id = "timeout-test-1"
    tasks_route._task_store[task_id] = TaskResponse(task_id=task_id, status=TaskStatus.PENDING)

    await tasks_route._run(task_id, TaskRequest(task="Hang forever"), HangingGraph())

    stored = tasks_route._task_store[task_id]
    assert stored.status == TaskStatus.FAILED
    assert "timed out" in (stored.error or "").lower()
