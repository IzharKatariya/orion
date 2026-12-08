from pydantic import BaseModel, Field
from typing import Optional, List, Any, Dict, Literal
from enum import Enum
import uuid
from datetime import datetime

class TaskStatus(str, Enum):
    PENDING = "pending"
    DECOMPOSING = "decomposing"
    EXECUTING = "executing"
    CORRECTING = "correcting"
    EVALUATING = "evaluating"
    COMPLETED = "completed"
    NEEDS_REVIEW = "needs_review"
    BLOCKED = "blocked"
    FAILED = "failed"

class TaskRequest(BaseModel):
    task: str = Field(..., min_length=10, max_length=4000)
    context: Optional[Dict[str, Any]] = None
    max_loops: Optional[int] = Field(default=None, ge=1, le=5)
    require_code: bool = False

    model_config = {"json_schema_extra": {
        "example": {
            "task": "Analyse the financial health of Tesla using DCF valuation "
                    "and ratio analysis, then write a Python summary report.",
            "require_code": True
        }
    }}

class SubTaskResult(BaseModel):
    agent: str
    output: str
    confidence: float
    tokens_used: int
    latency_ms: float
    correction_iterations: int = 0
    cache_hit: bool = False
    mcp_tools_called: List[str] = []

class FeedbackRequest(BaseModel):
    rating: Literal["up", "down"]
    comment: Optional[str] = Field(default=None, max_length=1000)

class FeedbackResponse(BaseModel):
    task_id: str
    rating: Literal["up", "down"]
    comment: Optional[str] = None
    submitted_at: datetime = Field(default_factory=datetime.utcnow)
    persisted_to: Literal["redis", "memory"] = "memory"

class TaskResponse(BaseModel):
    task_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    status: TaskStatus
    created_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None
    final_output: Optional[str] = None
    sub_task_results: List[SubTaskResult] = []
    total_tokens: int = 0
    total_latency_ms: float = 0.0
    final_confidence: float = 0.0
    evaluation_score: Optional[float] = None
    trace_id: Optional[str] = None
    guardrail_triggered: bool = False
    pii_redacted: List[str] = []
    escalated: bool = False
    escalation_reason: Optional[str] = None
    correction_iterations: int = 1
    sub_tasks: List[str] = []
    cache_hit: bool = False
    langsmith_url: Optional[str] = None
    feedback: Optional[FeedbackResponse] = None
    error: Optional[str] = None
