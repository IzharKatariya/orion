from typing import TypedDict, List, Optional, Dict, Any
from app.schemas.agent import AgentOutput, AgentTrace
from app.schemas.task import TaskStatus

class AgentState(TypedDict):
    task_id: str
    original_task: str
    context: Optional[Dict[str, Any]]

    sub_tasks: List[str]
    current_sub_task_index: int

    researcher_output: Optional[AgentOutput]
    coder_output: Optional[AgentOutput]
    validator_output: Optional[AgentOutput]
    critic_output: Optional[AgentOutput]

    correction_iteration: int
    max_loops: int
    needs_correction: bool
    current_confidence: float
    confidence_threshold: float

    final_output: Optional[str]
    status: TaskStatus
    error: Optional[str]
    escalated: bool
    escalation_reason: Optional[str]

    all_traces: List[AgentTrace]
    total_tokens: int
    total_latency_ms: float

    require_code: bool
    evaluation_complete: bool
    mcp_tools_used: List[str]
