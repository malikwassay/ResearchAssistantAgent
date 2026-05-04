import logging
from src.graph.state import ResearchState
from src.rag.vector_store import get_vector_store

logger = logging.getLogger(__name__)


def retriever_node(state: ResearchState) -> dict:
    """
    Perform semantic search against the FAISS vector store for each refined query.
    Deduplicates results by content and accumulates unique documents across iterations.
    """
    import os
    top_k = int(os.getenv("TOP_K_DOCUMENTS", "6"))

    queries = state.get("refined_queries", [state["topic"]])
    existing_docs = state.get("documents", [])
    existing_sources = set(state.get("sources", []))

    vs = get_vector_store()
    seen_content: set[str] = {d["content"][:100] for d in existing_docs}
    new_docs: list[dict] = []
    new_sources: set[str] = set()

    for query in queries:
        try:
            results = vs.search(query, k=top_k)
            for doc in results:
                key = doc["content"][:100]
                if key not in seen_content:
                    seen_content.add(key)
                    new_docs.append(doc)
                    new_sources.add(doc["source"])
        except Exception as exc:
            logger.error("Retrieval failed for query '%s': %s", query, exc)

    all_docs = existing_docs + new_docs
    all_sources = sorted(existing_sources | new_sources)

    logger.info(
        "Retriever: %d new docs retrieved, %d total docs, %d sources",
        len(new_docs), len(all_docs), len(all_sources),
    )

    return {"documents": all_docs, "sources": all_sources}
