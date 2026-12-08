from pydantic import BaseModel, Field
from typing import Optional, Dict, Any

class EvalMetrics(BaseModel):
    groundedness: float = Field(ge=0.0, le=1.0)
    answer_relevance: float = Field(ge=0.0, le=1.0)
    context_relevance: float = Field(ge=0.0, le=1.0)
    coherence: float = Field(ge=0.0, le=1.0)
    overall_score: float = Field(ge=0.0, le=1.0)

class TruLensResult(BaseModel):
    task_id: str
    agent_role: str
    record_id: Optional[str] = None
    metrics: EvalMetrics
    feedback_raw: Dict[str, Any] = {}
    passed: bool
    failure_reason: Optional[str] = None
