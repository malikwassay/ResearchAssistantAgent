import logging
from src.graph.state import ResearchState
from src.utils.llm import get_llm

logger = logging.getLogger(__name__)

_MAX_DOC_CHARS = 5000


def _build_sources_section(sources: list[str]) -> str:
    if not sources:
        return "- No external sources (LLM knowledge base)"
    return "\n".join(f"- {s}" for s in sources)


def notes_generator_node(state: ResearchState) -> dict:
    """
    Generate final structured research notes with clearly delineated sections.
    Output is grounded in retrieved documents to avoid hallucination.
    """
    llm = get_llm(temperature=0.3)
    topic = state["topic"]
    summary = state.get("summary", "")
    documents = state.get("documents", [])
    sources = state.get("sources", [])
    user_answers = state.get("user_answers", [])
    follow_up_questions = state.get("follow_up_questions", [])

    # Build document context (deduplicated snippets)
    doc_snippets = "\n\n".join(
        f"[{d.get('source', 'Unknown')}]: {d.get('content', '')[:300]}"
        for d in documents[:12]
    )[:_MAX_DOC_CHARS]

    user_context = ""
    if user_answers:
        pairs = "\n".join(
            f"- {q} → {a}"
            for q, a in zip(follow_up_questions, user_answers)
        )
        user_context = f"\nUser Preferences (from follow-up Q&A):\n{pairs}\n"

    prompt = f"""You are an expert research note-taker. Create comprehensive, structured notes on "{topic}".

Research Summary:
{summary[:2000] if summary else "No summary available."}

Supporting Document Snippets:
{doc_snippets if doc_snippets else "No documents retrieved."}
{user_context}

Generate well-organized research notes using EXACTLY this structure:

## Key Concepts
[Define and explain 4-6 core concepts. Use bullet points.]

## Important Points
[List 6-10 critical facts, insights, or takeaways as bullet points.]

## Examples and Applications
[Provide 3-5 concrete real-world examples or use cases.]

## Technical Deep Dive
[Explain the underlying mechanisms, methods, or architecture in moderate detail.]

## Current Trends and Future Outlook
[Describe recent developments and where the field/topic is heading.]

## Summary
[Write 2-3 paragraphs synthesizing everything into a cohesive conclusion.]

## Sources
{_build_sources_section(sources)}

Rules:
- Be factual and grounded in the retrieved content.
- Use clear, precise language.
- Do NOT invent statistics or citations not present in documents.
- Structure output with markdown headings and bullet points as shown."""

    try:
        response = llm.invoke([{"role": "user", "content": prompt}])
        notes = response.content.strip()
    except Exception as exc:
        logger.error("notes_generator_node failed: %s", exc)
        notes = f"# Research Notes: {topic}\n\n{summary}\n\n## Sources\n{_build_sources_section(sources)}"

    logger.info("Notes generator produced %d chars of notes.", len(notes))
    return {"notes": notes, "finalized": True}
