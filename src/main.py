import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

from src.api.routes import router  # noqa: E402 (after dotenv load)


def _load_sample_documents() -> None:
    """Populate the vector store with sample documents on first startup."""
    from src.rag.vector_store import get_vector_store
    from langchain_core.documents import Document

    vs = get_vector_store()
    if not vs.is_empty:
        logger.info("Vector store already populated (%d vectors). Skipping sample load.", vs.document_count())
        return

    docs_dir = Path("data/sample_docs")
    if not docs_dir.exists():
        logger.warning("data/sample_docs directory not found. Skipping sample document load.")
        return

    documents: list[Document] = []
    for txt_file in sorted(docs_dir.glob("*.txt")):
        try:
            content = txt_file.read_text(encoding="utf-8")
            documents.append(Document(page_content=content, metadata={"source": txt_file.stem}))
            logger.info("Queued sample document: %s", txt_file.name)
        except Exception as exc:
            logger.error("Failed to read %s: %s", txt_file, exc)

    if documents:
        vs.add_documents(documents)
        logger.info("Loaded %d sample documents into vector store.", len(documents))


app = FastAPI(
    title="Research Assistant Agent",
    description=(
        "A production-ready AI Research Assistant powered by LangGraph, Groq, and FAISS RAG. "
        "Supports multi-iteration research loops, interactive follow-up questioning, "
        "session management, and PDF export."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1", tags=["Research"])


@app.on_event("startup")
async def startup_event():
    logger.info("=== Research Assistant Agent starting up ===")
    _load_sample_documents()
    logger.info("=== Startup complete ===")


@app.get("/", tags=["Root"])
async def root():
    return {
        "name": "Research Assistant Agent",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/v1/health",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        reload=True,
        log_level="info",
    )
