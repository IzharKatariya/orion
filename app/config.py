from functools import lru_cache
from typing import Optional
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    groq_api_key: str

    redis_url: str = "redis://localhost:6379"
    redis_semantic_cache_ttl: int = 3600
    semantic_cache_threshold: float = 0.92

    pinecone_api_key: str = ""
    pinecone_index: str = "orion-index"

    max_correction_loops: int = 3
    confidence_threshold: float = 0.75

    supervisor_model: str = "openai/gpt-oss-120b"
    researcher_model: str = "openai/gpt-oss-20b"
    coder_model: str = "openai/gpt-oss-120b"
    validator_model: str = "openai/gpt-oss-20b"
    critic_model: str = "openai/gpt-oss-120b"

    fallback_model: str = "openai/gpt-oss-20b"
    secondary_fallback_model: str = "openai/gpt-oss-120b"
    tertiary_fallback_model: str = ""
    llm_timeout_seconds: float = 30.0
    llm_max_retries: int = 3
    llm_retry_base_delay: float = 1.0
    llm_retry_max_delay: float = 8.0
    pipeline_timeout_seconds: float = 120.0

    enable_llm_guardrail: bool = False
    prompt_guard_model: str = "meta-llama/llama-prompt-guard-2-22m"
    prompt_guard_threshold: float = 0.80
    prompt_guard_timeout_seconds: float = 5.0

    app_host: str = "0.0.0.0"
    app_port: int = 8000
    environment: str = "development"

    trulens_database_url: str = "sqlite:///orion_trulens.db"

    mcp_server_host: str = "localhost"
    mcp_server_port: int = 9000

    langsmith_api_key: str = ""
    langsmith_project: str = "orion"
    langchain_tracing_v2: str = "false"
    langchain_endpoint: str = "https://api.smith.langchain.com"

    model_config = {
        "env_file": ".env",
        "case_sensitive": False,
        "extra": "ignore",
    }

@lru_cache
def get_settings() -> Settings:
    return Settings()
