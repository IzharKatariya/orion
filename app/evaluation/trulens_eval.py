import asyncio
from app.schemas.evaluation import TruLensResult, EvalMetrics
from app.config import get_settings
import structlog

logger = structlog.get_logger()
settings = get_settings()

class TruLensEvaluator:

    def __init__(self):
        self._initialized = False

    def initialize(self) -> None:
        self._initialized = True
        logger.info("evaluator_ready", mode="heuristic")

    async def evaluate(
        self,
        task_id: str,
        agent_role: str,
        question: str,
        answer: str,
        context: str = "",
    ) -> TruLensResult:
        metrics = self._heuristic(question, answer, context)
        passed = metrics.overall_score >= 0.6

        logger.info(
            "eval_done",
            task_id=task_id,
            agent=agent_role,
            score=round(metrics.overall_score, 3),
            passed=passed,
        )

        return TruLensResult(
            task_id=task_id,
            agent_role=agent_role,
            metrics=metrics,
            passed=passed,
            failure_reason=None if passed else "below threshold",
        )

    def _heuristic(self, question: str, answer: str, context: str) -> EvalMetrics:
        if not answer:
            return EvalMetrics(
                groundedness=0.0, answer_relevance=0.0,
                context_relevance=0.0, coherence=0.0, overall_score=0.0,
            )

        q_words = set(question.lower().split())
        a_words = set(answer.lower().split())
        overlap = len(q_words & a_words) / max(len(q_words), 1)
        relevance = min(1.0, overlap * 2 + 0.4)
        groundedness = 0.75 if context and len(answer) > 50 else 0.5
        ctx_rel = 0.7 if context else 0.6
        coherence = min(1.0, len(answer) / 500)
        overall = (groundedness + relevance + ctx_rel + coherence) / 4

        return EvalMetrics(
            groundedness=groundedness,
            answer_relevance=relevance,
            context_relevance=ctx_rel,
            coherence=coherence,
            overall_score=overall,
        )
