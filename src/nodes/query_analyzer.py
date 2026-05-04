import logging
from src.graph.state import ResearchState
from src.utils.llm import get_llm
from src.utils.json_parser import parse_json

logger = logging.getLogger(__name__)


def query_analyzer_node(state: ResearchState) -> dict:
    """
    Break the topic into multiple targeted search queries.
    On subsequent iterations, refine queries to cover gaps identified in the summary.
    When user_answers are present, incorporate them for focused retrieval.
    """
    llm = get_llm(temperature=0.4)
    topic = state["topic"]
    iteration = state.get("iteration", 0)
    summary = state.get("summary", "")
    user_answers = state.get("user_answers", [])
    follow_up_questions = state.get("follow_up_questions", [])

    if iteration == 0 and not user_answers:
        prompt = f"""You are a research query strategist.

Topic: "{topic}"

Generate 4-5 diverse search queries covering different angles of this topic:
- Core definition and fundamentals
- Key mechanisms / how it works
- Applications and real-world use cases
- Recent trends or challenges
- Comparisons or alternatives

Return ONLY valid JSON:
{{"queries": ["query1", "query2", "query3", "query4", "query5"]}}"""

    elif user_answers:
        qa_pairs = ""
        for i, (q, a) in enumerate(
            zip(follow_up_questions, user_answers), start=1
        ):
            qa_pairs += f"Q{i}: {q}\nA{i}: {a}\n"

        prompt = f"""You are a research query strategist.

Topic: "{topic}"
Previous Summary: {summary[:600] if summary else "None"}

User Follow-up Q&A:
{qa_pairs}

Generate 4-5 refined search queries that directly address the user's interests and gaps identified from the Q&A.

Return ONLY valid JSON:
{{"queries": ["query1", "query2", "query3", "query4"]}}"""

    else:
        prompt = f"""You are a research query strategist.

Topic: "{topic}"
Iteration: {iteration}
Current Summary: {summary[:600] if summary else "None"}

The current summary may have gaps. Generate 3-4 deeper or more specific search queries
to fill those gaps. Avoid repeating what is already well-covered.

Return ONLY valid JSON:
{{"queries": ["query1", "query2", "query3"]}}"""

    try:
        response = llm.invoke([{"role": "user", "content": prompt}])
        data = parse_json(response.content, default={"queries": [topic]})
        queries = data.get("queries", [topic])
        if not queries:
            queries = [topic]
    except Exception as exc:
        logger.error("query_analyzer_node failed: %s", exc)
        queries = [topic]

    logger.info("Query analyzer produced %d queries (iteration=%d)", len(queries), iteration)
    return {"refined_queries": queries}
