import logging
import os
from pathlib import Path
from typing import Optional

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class VectorStore:
    """FAISS-backed vector store with HuggingFace sentence-transformer embeddings."""

    def __init__(self, index_path: str, embedding_model: str):
        self.index_path = Path(index_path)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=512,
            chunk_overlap=64,
            length_function=len,
        )
        logger.info("Loading embedding model: %s", embedding_model)
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        self.vectorstore: Optional[FAISS] = None
        self._load()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_texts(self, texts: list[str], sources: Optional[list[str]] = None) -> int:
        """Chunk and embed plain-text strings. Returns number of chunks added."""
        if sources is None:
            sources = ["user_upload"] * len(texts)
        documents = [
            Document(page_content=t, metadata={"source": s})
            for t, s in zip(texts, sources)
        ]
        return self.add_documents(documents)

    def add_documents(self, documents: list[Document]) -> int:
        """Chunk and embed LangChain Document objects. Returns number of chunks added."""
        chunks = self.text_splitter.split_documents(documents)
        if not chunks:
            return 0
        if self.vectorstore is None:
            self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        else:
            self.vectorstore.add_documents(chunks)
        self._save()
        logger.info("Added %d chunks to vector store.", len(chunks))
        return len(chunks)

    def search(self, query: str, k: int = 6) -> list[dict]:
        """Semantic similarity search. Returns list of {content, source, score}."""
        if self.vectorstore is None:
            logger.warning("Vector store is empty — no documents ingested yet.")
            return []
        try:
            results = self.vectorstore.similarity_search_with_score(query, k=k)
            return [
                {
                    "content": doc.page_content,
                    "source": doc.metadata.get("source", "Unknown"),
                    "score": float(score),
                }
                for doc, score in results
            ]
        except Exception as exc:
            logger.error("Vector store search failed: %s", exc)
            return []

    @property
    def is_empty(self) -> bool:
        return self.vectorstore is None

    def document_count(self) -> int:
        if self.vectorstore is None:
            return 0
        try:
            return self.vectorstore.index.ntotal
        except Exception:
            return -1

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load(self) -> None:
        faiss_file = self.index_path / "index.faiss"
        if faiss_file.exists():
            try:
                self.vectorstore = FAISS.load_local(
                    str(self.index_path),
                    self.embeddings,
                    allow_dangerous_deserialization=True,
                )
                logger.info(
                    "Loaded FAISS index from %s (%d vectors).",
                    self.index_path,
                    self.document_count(),
                )
            except Exception as exc:
                logger.error("Failed to load FAISS index: %s. Starting fresh.", exc)
                self.vectorstore = None

    def _save(self) -> None:
        if self.vectorstore is None:
            return
        self.index_path.mkdir(parents=True, exist_ok=True)
        self.vectorstore.save_local(str(self.index_path))
        logger.debug("FAISS index saved to %s.", self.index_path)


# ---------------------------------------------------------------------------
# Singleton accessor
# ---------------------------------------------------------------------------

_instance: Optional[VectorStore] = None


def get_vector_store() -> VectorStore:
    global _instance
    if _instance is None:
        _instance = VectorStore(
            index_path=os.getenv("FAISS_INDEX_PATH", "./data/faiss_index"),
            embedding_model=os.getenv(
                "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            ),
        )
    return _instance
