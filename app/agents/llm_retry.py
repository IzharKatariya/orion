import asyncio
import re
from typing import Any, List, Optional, Tuple
import structlog
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    NotFoundError,
    RateLimitError,
)
from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)
from app.config import get_settings

logger = structlog.get_logger()

_RETRY_IN_RE = re.compile(r"try again in\s+(\d+(?:\.\d+)?)\s*(ms|s)", re.IGNORECASE)
_LONG_RETRY_RE = re.compile(r"try again in\s+\d+(?:\.\d+)?\s*(?:h|m(?!s))", re.IGNORECASE)

def _extract_retry_after_seconds(exc: Optional[BaseException]) -> Optional[float]:
    if exc is None:
        return None
    resp = getattr(exc, "response", None)
    if resp is not None:
        headers = getattr(resp, "headers", None) or {}
        ra = headers.get("retry-after") or headers.get("Retry-After")
        if ra:
            try:
                return float(ra)
            except (TypeError, ValueError):
                pass
    match = _RETRY_IN_RE.search(str(exc))
    if match:
        val = float(match.group(1))
        return val / 1000.0 if match.group(2).lower() == "ms" else val
    return None

def _is_daily_rate_limit(exc: BaseException) -> bool:
    if not (
        isinstance(exc, RateLimitError)
        or (isinstance(exc, APIStatusError) and exc.status_code == 429)
    ):
        return False
    msg = str(exc).lower()
    return (
        "tokens per day" in msg
        or "(tpd)" in msg
        or "request too large" in msg
        or bool(_LONG_RETRY_RE.search(msg))
    )

def _is_long_rate_limit(exc: BaseException, threshold_s: float = 15.0) -> bool:
    if _is_daily_rate_limit(exc):
        return True
    if not (
        isinstance(exc, RateLimitError)
        or (isinstance(exc, APIStatusError) and exc.status_code == 429)
    ):
        return False
    hint = _extract_retry_after_seconds(exc)
    return hint is not None and hint > threshold_s

def _is_retryable_exception(exc: BaseException, has_next_fallback: bool = True) -> bool:
    if _is_daily_rate_limit(exc):
        return False
    if has_next_fallback and _is_long_rate_limit(exc, threshold_s=15.0):
        return False
    if isinstance(
        exc,
        (
            RateLimitError,
            APITimeoutError,
            APIConnectionError,
            InternalServerError,
            TimeoutError,
            asyncio.TimeoutError,
        ),
    ):
        return True
    if isinstance(exc, APIStatusError):
        if exc.status_code == 400 and "tool_use_failed" in str(exc):
            return True
        return exc.status_code == 429 or exc.status_code >= 500
    return False

def _should_fallback(exc: BaseException) -> bool:
    return (
        _is_retryable_exception(exc, has_next_fallback=False)
        or _is_daily_rate_limit(exc)
        or isinstance(exc, NotFoundError)
    )

def resolve_fallback_model(primary_model: str) -> Optional[str]:
    settings = get_settings()
    if settings.fallback_model and settings.fallback_model != primary_model:
        return settings.fallback_model
    if (
        settings.secondary_fallback_model
        and settings.secondary_fallback_model != primary_model
    ):
        return settings.secondary_fallback_model
    return None

def _build_candidate_models(
    primary_model: str, explicit_fallback: Optional[str]
) -> List[str]:
    settings = get_settings()
    resolved_fallback = (
        explicit_fallback
        if explicit_fallback is not None
        else resolve_fallback_model(primary_model)
    )
    candidates: List[str] = [primary_model]
    if resolved_fallback and resolved_fallback not in candidates:
        candidates.append(resolved_fallback)

    uses_configured_chain = explicit_fallback in (
        None,
        settings.fallback_model,
        settings.secondary_fallback_model,
    )
    tertiary = getattr(settings, "tertiary_fallback_model", "")
    if uses_configured_chain and tertiary and tertiary not in candidates:
        candidates.append(tertiary)
    return candidates

async def _call_with_retry(
    client: AsyncOpenAI,
    model: str,
    role: str,
    task_id: str,
    timeout_seconds: float,
    max_retries: int,
    base_delay: float,
    max_delay: float,
    has_next_fallback: bool = True,
    **kwargs: Any,
) -> Any:
    def _log_retry(retry_state: RetryCallState) -> None:
        exc = retry_state.outcome.exception() if retry_state.outcome else None
        wait_s = retry_state.next_action.sleep if retry_state.next_action else 0.0
        logger.warning(
            "llm_call_retry",
            role=role,
            task_id=task_id,
            model=model,
            attempt=retry_state.attempt_number,
            wait_seconds=round(wait_s, 2),
            error_type=type(exc).__name__ if exc else "unknown",
            error=str(exc) if exc else "",
        )

    exp_wait = wait_exponential_jitter(initial=base_delay, max=max_delay)
    max_wait_cap = 15.0 if has_next_fallback else 30.0

    def _smart_wait(retry_state: RetryCallState) -> float:
        exc = retry_state.outcome.exception() if retry_state.outcome else None
        hint = _extract_retry_after_seconds(exc)
        if hint is not None:
            return min(max(hint + 0.5, base_delay), max_wait_cap)
        return exp_wait(retry_state)

    call_kwargs = dict(kwargs)
    if (
        model.startswith("qwen/")
        and isinstance(call_kwargs.get("max_tokens"), int)
        and call_kwargs["max_tokens"] > 800
    ):
        call_kwargs["max_tokens"] = 800

    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(max(1, max_retries)),
        wait=_smart_wait,
        retry=retry_if_exception(
            lambda exc: _is_retryable_exception(exc, has_next_fallback=has_next_fallback)
        ),
        before_sleep=_log_retry,
        reraise=True,
    ):
        with attempt:
            return await asyncio.wait_for(
                client.chat.completions.create(model=model, **call_kwargs),
                timeout=timeout_seconds,
            )

async def resilient_chat_completion(
    client: AsyncOpenAI,
    primary_model: str,
    role: str,
    task_id: str,
    fallback_model: Optional[str] = None,
    timeout_seconds: Optional[float] = None,
    max_retries: Optional[int] = None,
    base_delay: Optional[float] = None,
    max_delay: Optional[float] = None,
    **kwargs: Any,
) -> Tuple[Any, str]:
    settings = get_settings()
    resolved_timeout = (
        timeout_seconds if timeout_seconds is not None else settings.llm_timeout_seconds
    )
    resolved_retries = (
        max_retries if max_retries is not None else settings.llm_max_retries
    )
    resolved_base_delay = (
        base_delay if base_delay is not None else settings.llm_retry_base_delay
    )
    resolved_max_delay = (
        max_delay if max_delay is not None else settings.llm_retry_max_delay
    )

    candidates = _build_candidate_models(primary_model, fallback_model)

    for idx, model in enumerate(candidates):
        has_next = idx < len(candidates) - 1
        try:
            response = await _call_with_retry(
                client=client,
                model=model,
                role=role,
                task_id=task_id,
                timeout_seconds=resolved_timeout,
                max_retries=resolved_retries,
                base_delay=resolved_base_delay,
                max_delay=resolved_max_delay,
                has_next_fallback=has_next,
                **kwargs,
            )
            return response, model
        except Exception as exc:
            if not has_next or not _should_fallback(exc):
                raise
            next_model = candidates[idx + 1]
            logger.warning(
                "llm_fallback_triggered",
                role=role,
                task_id=task_id,
                primary_model=model,
                fallback_model=next_model,
                reason=type(exc).__name__,
                error=str(exc),
            )
    raise RuntimeError("unreachable")
