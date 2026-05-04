import logging
from src.graph.state import ResearchState
from src.utils.llm import get_llm
from src.utils.json_parser import parse_json

logger = logging.getLogger(__name__)


def decision_node(state: ResearchState) -> dict:
    """
    Decide whether to finalize research or continue looping.

    Logic:
    - If user has provided answers → use LLM to evaluate completeness → finalize if satisfied.
    - If no user answers → increment iteration counter; routing function handles loop vs await.
    """
    llm = get_llm(temperature=0.1)
    topic = state["topic"]
    summary = state.get("summary", "")
    user_answers = state.get("user_answers", [])
    follow_up_questions = state.get("follow_up_questions", [])
    current_iteration = state.get("iteration", 0)
    new_iteration = current_iteration + 1

    finalized = False

    if user_answers and summary:
        qa_pairs = "\n".join(
            f"Q: {q}\nA: {a}"
            for q, a in zip(follow_up_questions, user_answers)
        )
        prompt = f"""You are a research quality evaluator.

Topic: "{topic}"

Current Research Summary:
{summary[:1200]}

User's Answers to Follow-up Questions:
{qa_pairs}

Evaluate: Is the research now comprehensive enough to generate final structured notes?
Consider whether the user's answers have been addressed by the existing summary and
whether any critical gaps remain.

Return ONLY valid JSON:
{{"complete": true_or_false, "reason": "brief explanation"}}"""

        try:
            response = llm.invoke([{"role": "user", "content": prompt}])
            data = parse_json(response.content, default={"complete": True})
            finalized = bool(data.get("complete", True))
            reason = data.get("reason", "")
            logger.info("Decision: finalized=%s, reason=%s", finalized, reason)
        except Exception as exc:
            logger.error("decision_node LLM call failed: %s", exc)
            finalized = True  # safe default: finalize rather than infinite loop

    else:
        # No user answers yet — routing function will decide loop vs await_input
        finalized = False
        logger.info(
            "Decision: no user answers yet, iteration=%d→%d", current_iteration, new_iteration
        )

    return {"iteration": new_iteration, "finalized": finalized}
