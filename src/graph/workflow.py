import logging
from typing import Literal

from langgraph.graph import StateGraph, START, END

from src.graph.state import ResearchState
from src.nodes.query_analyzer import query_analyzer_node
from src.nodes.retriever import retriever_node
from src.nodes.summarizer import summarizer_node
from src.nodes.followup import followup_generator_node
from src.nodes.decision import decision_node
from src.nodes.notes_generator import notes_generator_node

logger = logging.getLogger(__name__)


def route_after_decision(state: ResearchState) -> Literal["loop", "finalize", "await_input"]:
    """
    Route after the decision node:
    - "finalize"    → notes_generator → END
    - "loop"        → retriever (real LangGraph loop)
    - "await_input" → END (return follow-up questions to user)
    """
    if state.get("finalized", False):
        return "finalize"
    if state.get("iteration", 0) >= state.get("max_iterations", 2):
        return "await_input"
    return "loop"


def create_workflow():
    """Build and compile the LangGraph research workflow."""
    workflow = StateGraph(ResearchState)

    # Register nodes
    workflow.add_node("query_analyzer", query_analyzer_node)
    workflow.add_node("retriever", retriever_node)
    workflow.add_node("summarizer", summarizer_node)
    workflow.add_node("followup_generator", followup_generator_node)
    workflow.add_node("decision", decision_node)
    workflow.add_node("notes_generator", notes_generator_node)

    # Linear edges
    workflow.add_edge(START, "query_analyzer")
    workflow.add_edge("query_analyzer", "retriever")
    workflow.add_edge("retriever", "summarizer")
    workflow.add_edge("summarizer", "followup_generator")
    workflow.add_edge("followup_generator", "decision")

    # Conditional edge — implements the real LangGraph loop
    workflow.add_conditional_edges(
        "decision",
        route_after_decision,
        {
            "loop": "retriever",            # ← loop back
            "finalize": "notes_generator",  # ← finalize
            "await_input": END,             # ← wait for user
        },
    )

    workflow.add_edge("notes_generator", END)

    graph = workflow.compile()
    logger.info("LangGraph research workflow compiled successfully.")
    return graph


# Module-level compiled graph (singleton)
research_graph = create_workflow()
