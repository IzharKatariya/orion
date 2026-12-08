from prometheus_client import Counter, Histogram, Gauge, CollectorRegistry

REGISTRY = CollectorRegistry()

agent_calls_total = Counter(
    "orion_agent_calls_total",
    "Total agent LLM calls",
    ["agent_role", "cache_hit"],
    registry=REGISTRY,
)

task_completions_total = Counter(
    "orion_task_completions_total",
    "Completed tasks by status",
    ["status"],
    registry=REGISTRY,
)

correction_loops_total = Counter(
    "orion_correction_loops_total",
    "Self-correction loop iterations",
    registry=REGISTRY,
)

mcp_tool_calls_total = Counter(
    "orion_mcp_tool_calls_total",
    "MCP tool calls by tool name",
    ["tool_name", "success"],
    registry=REGISTRY,
)

agent_latency_ms = Histogram(
    "orion_agent_latency_ms",
    "Agent LLM latency in ms",
    ["agent_role"],
    buckets=[100, 250, 500, 1000, 2000, 5000, 10000],
    registry=REGISTRY,
)

task_latency_ms = Histogram(
    "orion_task_latency_ms",
    "End-to-end task latency in ms",
    buckets=[500, 1000, 2500, 5000, 10000, 30000, 60000],
    registry=REGISTRY,
)

eval_scores = Histogram(
    "orion_eval_scores",
    "TruLens evaluation scores per agent",
    ["agent_role"],
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    registry=REGISTRY,
)

active_tasks = Gauge(
    "orion_active_tasks",
    "Currently executing tasks",
    registry=REGISTRY,
)

confidence_gauge = Gauge(
    "orion_agent_confidence",
    "Latest confidence per agent",
    ["agent_role"],
    registry=REGISTRY,
)

mcp_registry_size = Gauge(
    "orion_mcp_registry_size",
    "Number of registered MCP tools",
    registry=REGISTRY,
)
guardrail_triggers_total = Counter(
    "orion_guardrail_triggers_total",
    "Guardrail detections by stage and reason",
    ["stage", "reason"],
    registry=REGISTRY,
)

pii_redactions_total = Counter(
    "orion_pii_redactions_total",
    "PII redactions by entity type",
    ["pii_type"],
    registry=REGISTRY,
)

human_escalations_total = Counter(
    "orion_human_escalations_total",
    "Tasks escalated for human review",
    ["reason"],
    registry=REGISTRY,
)

task_feedback_total = Counter(
    "orion_task_feedback_total",
    "User feedback submissions by rating",
    ["rating"],
    registry=REGISTRY,
)
