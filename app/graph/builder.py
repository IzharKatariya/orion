from functools import partial
from langgraph.graph import StateGraph, END
from app.graph.state import AgentState
from app.graph.nodes import (
    decompose_node, researcher_node, coder_node,
    validator_node, critic_node, correction_node, synthesize_node,
)
from app.graph.edges import (
    route_after_critic, route_after_decompose,
    route_after_researcher, route_after_validator,
)
from app.agents.supervisor import SupervisorAgent
from app.agents.researcher import ResearcherAgent
from app.agents.coder import CoderAgent
from app.agents.validator import ValidatorAgent
from app.agents.critic import CriticAgent
from app.evaluation.trulens_eval import TruLensEvaluator

def build_graph(
    supervisor: SupervisorAgent,
    researcher: ResearcherAgent,
    coder: CoderAgent,
    validator: ValidatorAgent,
    critic: CriticAgent,
    evaluator: TruLensEvaluator,
):
    graph = StateGraph(AgentState)

    graph.add_node("decompose", partial(decompose_node, supervisor=supervisor))
    graph.add_node("researcher", partial(researcher_node, agent=researcher, evaluator=evaluator))
    graph.add_node("coder", partial(coder_node, agent=coder, evaluator=evaluator))
    graph.add_node("validator", partial(validator_node, agent=validator, evaluator=evaluator))
    graph.add_node("critic", partial(critic_node, agent=critic, evaluator=evaluator))
    graph.add_node("correction", correction_node)
    graph.add_node("synthesize", partial(synthesize_node, supervisor=supervisor))

    graph.set_entry_point("decompose")

    graph.add_conditional_edges("decompose", route_after_decompose, {"researcher": "researcher"})
    graph.add_conditional_edges("researcher", route_after_researcher, {"coder": "coder", "validator": "validator"})
    graph.add_edge("coder", "validator")
    graph.add_conditional_edges("validator", route_after_validator, {"critic": "critic"})
    graph.add_conditional_edges("critic", route_after_critic, {"correction": "correction", "synthesize": "synthesize"})
    graph.add_edge("correction", "researcher")
    graph.add_edge("synthesize", END)

    return graph.compile()
