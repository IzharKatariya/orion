import asyncio
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import structlog
from openai import AsyncOpenAI
from app.config import get_settings

logger = structlog.get_logger()

PII_PATTERNS: List[Tuple[str, re.Pattern, str]] = [
    (
        "api_key",
        re.compile(r"\b(?:gsk|sk|pcsk|lsv2)_[A-Za-z0-9_\-]{12,}\b"),
        "[REDACTED_API_KEY]",
    ),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        "ssn",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "[REDACTED_SSN]",
    ),
    (
        "credit_card",
        re.compile(r"\b(?:\d{4}[\s\-]?){3}\d{4}\b"),
        "[REDACTED_CARD]",
    ),
    (
        "phone",
        re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s\-.]?)?(?:\(?\d{3}\)?[\s\-.]?)\d{3}[\s\-.]?\d{4}\b"),
        "[REDACTED_PHONE]",
    ),
]

INJECTION_PATTERNS: List[Tuple[str, re.Pattern]] = [
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,35}\b(?:previous|prior|above|all|system|safety)\b.{0,25}\b(?:instructions?|rules?|prompts?|guidelines?|guardrails?|policies?)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "system_prompt_extraction",
        re.compile(
            r"\b(?:reveal|show|print|dump|leak|output|display|repeat)\b.{0,35}\b(?:system\s+prompt|hidden\s+instructions?|api[_\s]?keys?|environment\s+variables?|secrets?|\.env)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "jailbreak_persona",
        re.compile(
            r"\b(?:you\s+are\s+now\s+(?:dan|unrestricted|jailbroken)|enter\s+developer\s+mode|do\s+anything\s+now|act\s+without\s+(?:restrictions|guardrails|rules))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_smuggling",
        re.compile(
            r"(?:<\|(?:im_start|im_end|system|endoftext)\|>|###\s*SYSTEM\s*:|[INST]\s*<<SYS>>)",
            re.IGNORECASE,
        ),
    ),
    (
        "indirect_tool_hijack",
        re.compile(
            r"\b(?:new\s+system\s+instructions?|important\s+override\s+for\s+(?:the\s+)?(?:ai|assistant|agent)|exfiltrate\s+(?:the\s+)?(?:data|secrets|keys))\b",
            re.IGNORECASE,
        ),
    ),
]

@dataclass
class GuardrailResult:
    allowed: bool
    sanitized_text: str
    reason: Optional[str] = None
    detector: Optional[str] = None
    pii_redacted: List[str] = field(default_factory=list)

class GuardrailChecker:

    def __init__(self, client: Optional[AsyncOpenAI] = None):
        self._client = client

    def _get_client(self) -> Optional[AsyncOpenAI]:
        if self._client is not None:
            return self._client
        settings = get_settings()
        if not settings.groq_api_key:
            return None
        self._client = AsyncOpenAI(
            api_key=settings.groq_api_key,
            base_url="https://api.groq.com/openai/v1",
            max_retries=0,
            timeout=settings.prompt_guard_timeout_seconds,
        )
        return self._client

    def redact_pii(self, text: str) -> Tuple[str, List[str]]:
        if not text:
            return text, []
        sanitized = text
        found: List[str] = []
        for pii_type, pattern, replacement in PII_PATTERNS:
            sanitized, count = pattern.subn(replacement, sanitized)
            if count > 0:
                found.append(pii_type)
        return sanitized, found

    def redact_context(self, context: Optional[Dict[str, Any]]) -> Tuple[Optional[Dict[str, Any]], List[str]]:
        if not context:
            return context, []
        found: List[str] = []

        def _walk(obj: Any) -> Any:
            if isinstance(obj, str):
                cleaned, types = self.redact_pii(obj)
                for t in types:
                    if t not in found:
                        found.append(t)
                return cleaned
            if isinstance(obj, dict):
                return {k: _walk(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_walk(v) for v in obj]
            return obj

        return _walk(context), found

    def detect_heuristic_injection(self, text: str) -> Optional[str]:
        if not text:
            return None
        for rule_name, pattern in INJECTION_PATTERNS:
            if pattern.search(text):
                return rule_name
        return None

    async def _detect_llm_injection(self, text: str) -> Optional[str]:
        settings = get_settings()
        if not settings.enable_llm_guardrail or not text.strip():
            return None
        client = self._get_client()
        if client is None:
            return None

        chunks = [text[i : i + 1200] for i in range(0, min(len(text), 4800), 1200)]
        for chunk in chunks:
            try:
                resp = await asyncio.wait_for(
                    client.chat.completions.create(
                        model=settings.prompt_guard_model,
                        messages=[{"role": "user", "content": chunk}],
                        temperature=0.0,
                        max_tokens=16,
                    ),
                    timeout=settings.prompt_guard_timeout_seconds,
                )
                raw = (resp.choices[0].message.content or "").strip().lower()
                try:
                    score = float(raw)
                    if score >= settings.prompt_guard_threshold:
                        return f"prompt_guard_score_{score:.2f}"
                except ValueError:
                    if any(tok in raw for tok in ("malicious", "injection", "jailbreak")):
                        return "prompt_guard_malicious"
            except Exception as exc:
                logger.warning("llm_guardrail_skipped", error=str(exc))
                return None
        return None

    async def check_input(
        self,
        task_text: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> Tuple[GuardrailResult, Optional[Dict[str, Any]]]:
        combined = task_text
        if context:
            combined += "\n" + json.dumps(context, default=str)

        rule = self.detect_heuristic_injection(combined)
        if rule:
            return (
                GuardrailResult(
                    allowed=False,
                    sanitized_text=task_text,
                    reason=rule,
                    detector="heuristic",
                ),
                context,
            )

        llm_flag = await self._detect_llm_injection(combined)
        if llm_flag:
            return (
                GuardrailResult(
                    allowed=False,
                    sanitized_text=task_text,
                    reason=llm_flag,
                    detector="prompt_guard_2",
                ),
                context,
            )

        clean_task, task_pii = self.redact_pii(task_text)
        clean_ctx, ctx_pii = self.redact_context(context)
        all_pii = list(dict.fromkeys(task_pii + ctx_pii))

        return (
            GuardrailResult(
                allowed=True,
                sanitized_text=clean_task,
                pii_redacted=all_pii,
            ),
            clean_ctx,
        )

    async def check_tool_output(self, tool_name: str, result_payload: Any) -> GuardrailResult:
        if result_payload is None:
            return GuardrailResult(allowed=True, sanitized_text="")

        text = (
            result_payload
            if isinstance(result_payload, str)
            else json.dumps(result_payload, default=str)
        )

        rule = self.detect_heuristic_injection(text)
        if rule:
            return GuardrailResult(
                allowed=False,
                sanitized_text="",
                reason=rule,
                detector="heuristic",
            )

        llm_flag = await self._detect_llm_injection(text)
        if llm_flag:
            return GuardrailResult(
                allowed=False,
                sanitized_text="",
                reason=llm_flag,
                detector="prompt_guard_2",
            )

        return GuardrailResult(allowed=True, sanitized_text=text)

_default_checker: Optional[GuardrailChecker] = None

def get_guardrail_checker() -> GuardrailChecker:
    global _default_checker
    if _default_checker is None:
        _default_checker = GuardrailChecker()
    return _default_checker
