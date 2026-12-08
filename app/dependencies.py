from app.cache.semantic_cache import SemanticCache
from app.observability.tracer import AgentTracer
from app.rag.retriever import HybridRetriever
from app.rag.indexer import DocumentIndexer
from app.evaluation.trulens_eval import TruLensEvaluator
from app.mcp_server.server import initialise_mcp_server, registry as mcp_registry
from app.mcp_server.client import MCPClient
from app.agents.supervisor import SupervisorAgent
from app.agents.researcher import ResearcherAgent
from app.agents.coder import CoderAgent
from app.agents.validator import ValidatorAgent
from app.agents.critic import CriticAgent
from app.graph.builder import build_graph
from app.config import get_settings
from app.observability.langsmith_tracer import setup_langsmith

settings = get_settings()

_cache = SemanticCache()
_tracer = AgentTracer()
_retriever = HybridRetriever()
_indexer = DocumentIndexer()
_evaluator = TruLensEvaluator()
_mcp_client = MCPClient(mcp_registry)

_supervisor = SupervisorAgent(_cache, _tracer, _mcp_client, settings.supervisor_model)
_researcher = ResearcherAgent(_cache, _tracer, _mcp_client, _retriever, settings.researcher_model)
_coder = CoderAgent(_cache, _tracer, _mcp_client, settings.coder_model)
_validator = ValidatorAgent(_cache, _tracer, _mcp_client, settings.validator_model)
_critic = CriticAgent(
    _cache, _tracer, _mcp_client,
    settings.critic_model, settings.confidence_threshold,
)

_graph = None

async def startup():
    setup_langsmith()
    await _cache.connect()
    await _retriever.connect()
    await _indexer.connect()
    await initialise_mcp_server()
    _evaluator.initialize()

    global _graph
    _graph = build_graph(
        supervisor=_supervisor,
        researcher=_researcher,
        coder=_coder,
        validator=_validator,
        critic=_critic,
        evaluator=_evaluator,
    )

async def shutdown():
    await _cache.disconnect()

def get_cache() -> SemanticCache:        return _cache
def get_tracer() -> AgentTracer:         return _tracer
def get_evaluator() -> TruLensEvaluator: return _evaluator
def get_graph():                          return _graph
def get_retriever() -> HybridRetriever:  return _retriever
def get_indexer() -> DocumentIndexer:    return _indexer
def get_mcp_client() -> MCPClient:       return _mcp_client
def get_mcp_registry():                  return mcp_registry
