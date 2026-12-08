from pydantic import BaseModel, Field
from typing import Any, Dict, List, Optional

class MCPToolParameter(BaseModel):
    name: str
    type: str
    description: str
    required: bool = True

class MCPTool(BaseModel):
    name: str
    description: str
    category: str
    parameters: List[MCPToolParameter]
    version: str = "1.0.0"

class MCPToolCall(BaseModel):
    tool_name: str
    arguments: Dict[str, Any]
    caller_agent: str
    task_id: str

class MCPToolResult(BaseModel):
    tool_name: str
    success: bool
    result: Optional[Any] = None
    error: Optional[str] = None
    execution_ms: float = 0.0

    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
