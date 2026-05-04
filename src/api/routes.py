import logging
import os
import tempfile
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src.graph.state import ResearchState
from src.graph.workflow import research_graph
from src.rag.vector_store import get_vector_store
from src.utils.session_manager import (
    create_session_id,
    delete_session,
    list_sessions,
    load_session,
    save_session,
)
from src.utils.pdf_exporter import export_to_pdf

logger = logging.getLogger(__name__)
router = APIRouter()


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class ResearchRequest(BaseModel):
    topic: str = Field(..., min_length=2, description="Research topic")
    session_id: Optional[str] = Field(None, description="Existing session ID for follow-up")
    user_answers: Optional[List[str]] = Field(default_factory=list, description="Answers to follow-up questions")
    max_iterations: Optional[int] = Field(None, ge=1, le=5, description="Max internal loops (default from env)")


class ResearchResponse(BaseModel):
    session_id: str
    topic: str
    summary: str
    notes: str
    follow_up_questions: List[str]
    sources: List[str]
    status: str       # "needs_input" | "complete"
    iteration: int


class IngestRequest(BaseModel):
    documents: List[str] = Field(..., description="List of text documents to ingest")
    sources: Optional[List[str]] = Field(default_factory=list, description="Matching source names")


class IngestResponse(BaseModel):
    message: str
    chunks_added: int
    total_vectors: int


class SessionSummary(BaseModel):
    id: str
    topic: str
    status: str
    updated_at: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_initial_state(req: ResearchRequest) -> ResearchState:
    max_iter = req.max_iterations or int(os.getenv("MAX_ITERATIONS", "2"))
    return ResearchState(
        topic=req.topic,
        refined_queries=[],
        documents=[],
        summary="",
        notes="",
        follow_up_questions=[],
        user_answers=req.user_answers or [],
        finalized=False,
        iteration=0,
        max_iterations=max_iter,
        sources=[],
        session_id="",
    )


def _merge_previous_state(prev: dict, req: ResearchRequest) -> ResearchState:
    """Merge a loaded session's state with new user answers for a follow-up run."""
    max_iter = req.max_iterations or int(os.getenv("MAX_ITERATIONS", "2"))
    prev_state = prev.get("state", {})
    return ResearchState(
        topic=req.topic,
        refined_queries=prev_state.get("refined_queries", []),
        documents=prev_state.get("documents", []),
        summary=prev_state.get("summary", ""),
        notes="",
        follow_up_questions=prev_state.get("follow_up_questions", []),
        user_answers=req.user_answers or [],
        finalized=False,
        iteration=0,           # reset iteration counter for re-run
        max_iterations=max_iter,
        sources=prev_state.get("sources", []),
        session_id=prev.get("id", ""),
    )


def _state_to_response(state: ResearchState, session_id: str) -> ResearchResponse:
    finalized = state.get("finalized", False)
    status = "complete" if finalized and state.get("notes") else "needs_input"
    return ResearchResponse(
        session_id=session_id,
        topic=state["topic"],
        summary=state.get("summary", ""),
        notes=state.get("notes", ""),
        follow_up_questions=state.get("follow_up_questions", []),
        sources=state.get("sources", []),
        status=status,
        iteration=state.get("iteration", 0),
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post("/research", response_model=ResearchResponse, summary="Start or continue research")
async def research(req: ResearchRequest):
    """
    Start a new research session or continue an existing one with follow-up answers.

    - **First call**: provide only `topic`. Returns summary + follow-up questions.
    - **Follow-up call**: provide `topic`, `session_id`, and `user_answers`. Returns full notes.
    """
    # Build state
    if req.session_id:
        session_data = load_session(req.session_id)
        if session_data is None:
            raise HTTPException(status_code=404, detail=f"Session '{req.session_id}' not found.")
        state = _merge_previous_state(session_data, req)
        session_id = req.session_id
        logger.info("Continuing session %s for topic '%s'", session_id, req.topic)
    else:
        state = _build_initial_state(req)
        session_id = create_session_id()
        logger.info("Starting new session %s for topic '%s'", session_id, req.topic)

    state["session_id"] = session_id

    # Run the LangGraph workflow
    try:
        final_state: ResearchState = research_graph.invoke(state)
    except Exception as exc:
        logger.error("Graph invocation failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Research graph error: {exc}")

    # Persist session
    save_session(session_id, dict(final_state))

    return _state_to_response(final_state, session_id)


@router.post("/ingest", response_model=IngestResponse, summary="Ingest documents into the vector store")
async def ingest_documents(req: IngestRequest):
    """
    Add plain-text documents to the FAISS vector store so they can be retrieved
    during research sessions.
    """
    if not req.documents:
        raise HTTPException(status_code=400, detail="No documents provided.")

    sources = req.sources or []
    # Pad sources list if shorter than documents list
    while len(sources) < len(req.documents):
        sources.append(f"user_upload_{len(sources) + 1}")

    vs = get_vector_store()
    try:
        chunks_added = vs.add_texts(req.documents, sources)
    except Exception as exc:
        logger.error("Document ingestion failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Ingestion error: {exc}")

    return IngestResponse(
        message=f"Successfully ingested {len(req.documents)} document(s).",
        chunks_added=chunks_added,
        total_vectors=vs.document_count(),
    )


@router.get("/session/{session_id}", summary="Retrieve a research session")
async def get_session(session_id: str):
    """Return the full state of a saved research session."""
    data = load_session(session_id)
    if data is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return data


@router.get("/sessions", response_model=List[SessionSummary], summary="List all research sessions")
async def get_sessions():
    """Return a summary list of all saved research sessions."""
    return list_sessions()


@router.delete("/session/{session_id}", summary="Delete a research session")
async def remove_session(session_id: str):
    """Permanently delete a saved research session."""
    deleted = delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return {"message": f"Session '{session_id}' deleted."}


@router.post("/export/pdf/{session_id}", summary="Export research notes as PDF")
async def export_pdf(session_id: str, background_tasks: BackgroundTasks):
    """
    Generate a formatted PDF of the research session and return it as a file download.
    """
    session_data = load_session(session_id)
    if session_data is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")

    state = session_data.get("state", {})
    if not state.get("summary") and not state.get("notes"):
        raise HTTPException(status_code=400, detail="Session has no content to export.")

    try:
        tmp_path = export_to_pdf(state)
    except Exception as exc:
        logger.error("PDF export failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"PDF export error: {exc}")

    topic_slug = state.get("topic", "research").replace(" ", "_")[:40]
    filename = f"research_{topic_slug}_{session_id[:8]}.pdf"

    background_tasks.add_task(_cleanup_file, tmp_path)

    return FileResponse(
        path=tmp_path,
        media_type="application/pdf",
        filename=filename,
        background=None,  # don't delete before response is sent
    )


@router.get("/health", summary="Health check")
async def health():
    vs = get_vector_store()
    return {
        "status": "ok",
        "vector_store_vectors": vs.document_count(),
        "model": os.getenv("MODEL_NAME", "llama-3.3-70b-versatile"),
    }


def _cleanup_file(path: str) -> None:
    try:
        Path(path).unlink(missing_ok=True)
    except Exception:
        pass
