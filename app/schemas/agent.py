from pydantic import BaseModel, ConfigDict, Field
from typing import List, Optional, Dict, Any
from enum import Enum
from datetime import datetime

class AgentRole(str, Enum):
    SUPERVISOR = "supervisor"
    RESEARCHER = "researcher"
    CODER = "coder"
    VALIDATOR = "validator"
    CRITIC = "critic"

class ThoughtStep(BaseModel):
    step: int
    thought: str
    action: Optional[str] = None
    observation: Optional[str] = None
    mcp_tool_called: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)

class AgentOutput(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    agent_role: AgentRole
    task_id: str
    input_prompt: str
    raw_output: str
    structured_output: Optional[Dict[str, Any]] = None
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning_trace: List[ThoughtStep] = []
    tokens_used: int = 0
    latency_ms: float = 0.0
    model_used: str = ""
    cache_hit: bool = False
    iteration: int = 1
    mcp_tools_called: List[str] = []

class AgentTrace(BaseModel):
    task_id: str
    agent_role: AgentRole
    thoughts: List[ThoughtStep]
    final_answer: str
    confidence: float
    metadata: Dict[str, Any] = {}
