import logging
from src.graph.state import ResearchState
from src.utils.llm import get_llm
from src.utils.json_parser import parse_json

logger = logging.getLogger(__name__)


def followup_generator_node(state: ResearchState) -> dict:
    """
    Analyze the current summary to identify knowledge gaps and generate
    meaningful clarifying questions for the user.
    """
    llm = get_llm(temperature=0.5)
    topic = state["topic"]
    summary = state.get("summary", "")
    previous_questions = state.get("follow_up_questions", [])
    user_answers = state.get("user_answers", [])

    answered_context = ""
    if previous_questions and user_answers:
        pairs = "\n".join(
            f"- Q: {q}\n  A: {a}"
            for q, a in zip(previous_questions, user_answers)
        )
        answered_context = f"\nAlready answered questions:\n{pairs}\n"

    prompt = f"""You are a research assistant identifying knowledge gaps.

Topic: "{topic}"

Current Research Summary:
{summary[:1500] if summary else "No summary yet."}
{answered_context}

Based on the current state of research, generate 3-5 thoughtful follow-up questions that:
1. Target specific gaps or ambiguities in the current summary
2. Ask about technical depth the user may need ("Should I dive deeper into X?")
3. Explore dimensions not yet covered (history, trends, comparisons, risks)
4. Clarify the user's intent or use case if unclear
5. Avoid repeating already-answered questions

Make questions concise, specific, and useful.

Return ONLY valid JSON:
{{"questions": ["question1", "question2", "question3", "question4"]}}"""

    try:
        response = llm.invoke([{"role": "user", "content": prompt}])
        data = parse_json(response.content, default={"questions": []})
        questions = data.get("questions", [])
        if not questions:
            questions = [
                f"Would you like more technical depth on {topic}?",
                "Should I include recent trends and developments?",
                "Do you need real-world examples or case studies?",
            ]
    except Exception as exc:
        logger.error("followup_generator_node failed: %s", exc)
        questions = [
            f"Do you want more detail about any specific aspect of {topic}?",
            "Should I focus on practical applications or theoretical foundations?",
        ]

    logger.info("Follow-up generator produced %d questions.", len(questions))
    return {"follow_up_questions": questions}
