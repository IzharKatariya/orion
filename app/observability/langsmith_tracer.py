import os
import time
from typing import Optional, Dict, Any
from app.config import get_settings
import structlog

logger = structlog.get_logger()
settings = get_settings()

def setup_langsmith() -> bool:
    if not settings.langsmith_api_key:
        logger.warning("langsmith_disabled", reason="no API key set")
        return False

    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_ENDPOINT"] = settings.langchain_endpoint
    os.environ["LANGCHAIN_API_KEY"] = settings.langsmith_api_key
    os.environ["LANGCHAIN_PROJECT"] = settings.langsmith_project

    logger.info(
        "langsmith_enabled",
        project=settings.langsmith_project,
        endpoint=settings.langchain_endpoint,
    )
    return True

class LangSmithSpan:

    def __init__(
        self,
        name: str,
        task_id: str,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.name = name
        self.task_id = task_id
        self.metadata = metadata or {}
        self._start = None
        self._client = None

    def __enter__(self):
        self._start = time.monotonic()
        try:
            from langsmith import Client
            self._client = Client()
        except Exception:
            pass
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = (time.monotonic() - self._start) * 1000
        if exc_type:
            logger.error(
                "span_failed",
                name=self.name,
                task_id=self.task_id,
                error=str(exc_val),
                latency_ms=round(elapsed, 2),
            )
        else:
            logger.info(
                "span_complete",
                name=self.name,
                task_id=self.task_id,
                latency_ms=round(elapsed, 2),
            )
        return False
