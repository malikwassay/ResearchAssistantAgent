import logging
from src.graph.state import ResearchState
from src.utils.llm import get_llm

logger = logging.getLogger(__name__)

_MAX_DOC_CHARS = 8000


def _format_documents(documents: list[dict]) -> str:
    if not documents:
        return "No documents retrieved."
    parts = []
    for i, doc in enumerate(documents, start=1):
        source = doc.get("source", "Unknown")
        content = doc.get("content", "")[:600]
        parts.append(f"[Doc {i} | Source: {source}]\n{content}")
    return "\n\n".join(parts)[:_MAX_DOC_CHARS]


def summarizer_node(state: ResearchState) -> dict:
    """
    Synthesize retrieved documents into a coherent, non-duplicative summary.
    On subsequent iterations, the previous summary is extended with new findings.
    """
    llm = get_llm(temperature=0.2)
    topic = state["topic"]
    documents = state.get("documents", [])
    previous_summary = state.get("summary", "")
    iteration = state.get("iteration", 0)

    docs_text = _format_documents(documents)

    if not previous_summary:
        prompt = f"""You are a research synthesizer. Summarize the retrieved documents about "{topic}".

Documents:
{docs_text}

Write a comprehensive, well-structured summary covering:
- Core definition and key concepts
- How it works / main mechanisms
- Key applications and use cases
- Notable facts and figures

Be factual. Only use information from the documents above. Write in clear paragraphs."""

    else:
        prompt = f"""You are a research synthesizer updating an existing summary about "{topic}".

Previous Summary:
{previous_summary[:1500]}

New Documents Retrieved (iteration {iteration}):
{docs_text}

Update and extend the summary by integrating NEW information only. Avoid repeating what
is already covered. Add new sections or expand existing ones where new content warrants it.
Write in clear paragraphs. Be factual — only use document content."""

    try:
        response = llm.invoke([{"role": "user", "content": prompt}])
        summary = response.content.strip()
    except Exception as exc:
        logger.error("summarizer_node failed: %s", exc)
        summary = previous_summary or f"Unable to generate summary for '{topic}'."

    logger.info("Summarizer produced %d chars of summary.", len(summary))
    return {"summary": summary}
