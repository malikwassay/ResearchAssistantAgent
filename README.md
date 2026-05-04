# Research Assistant Agent

A production-ready AI Research Assistant powered by **LangGraph**, **Groq**, and **FAISS RAG**. It uses a real looping workflow to iteratively research a topic, generate structured notes, and interactively ask clarifying follow-up questions.

---

## Features

- **Real LangGraph Loop** — conditional edges route the graph back through retrieval until research is complete
- **RAG with FAISS** — semantic search over a local vector store using HuggingFace sentence-transformer embeddings
- **Groq Inference** — ultra-fast LLM inference via `llama-3.3-70b-versatile`
- **Interactive Follow-up** — agent surfaces knowledge gaps as questions; user answers refine the next retrieval pass
- **Session Management** — every research run is saved to disk and resumable via `session_id`
- **Structured Notes** — final output organized into Key Concepts, Important Points, Examples, Technical Deep Dive, Trends
- **PDF Export** — download any completed session as a formatted PDF
- **Document Ingestion** — add your own documents to the knowledge base at any time
- **FastAPI** — fully documented REST API with Swagger UI at `/docs`

---

## Architecture

### LangGraph Workflow (Real Loop)

```
START
  │
  ▼
query_analyzer   ← breaks topic into multi-angle search queries
  │
  ▼
retriever        ← FAISS semantic search, deduplicates across iterations
  │
  ▼
summarizer       ← synthesizes docs; extends summary on each loop
  │
  ▼
followup_generator ← identifies gaps, generates clarifying questions
  │
  ▼
decision         ← LLM evaluates completeness
  │
  ├── "loop"        ──────────────────────────► retriever  (internal loop)
  ├── "await_input" ──────────────────────────► END        (ask user)
  └── "finalize"    ──► notes_generator ──────► END        (complete)
```

### Shared State

```python
{
  "topic":               str,
  "refined_queries":     List[str],
  "documents":           List[dict],   # {content, source, score}
  "summary":             str,
  "notes":               str,
  "follow_up_questions": List[str],
  "user_answers":        List[str],
  "finalized":           bool,
  "iteration":           int,
  "max_iterations":      int,
  "sources":             List[str],
  "session_id":          str
}
```

---

## Project Structure

```
Research Assistant Agent/
├── src/
│   ├── graph/
│   │   ├── state.py              # ResearchState TypedDict
│   │   └── workflow.py           # LangGraph StateGraph + conditional routing
│   ├── nodes/
│   │   ├── query_analyzer.py     # Multi-angle query generation
│   │   ├── retriever.py          # FAISS semantic search
│   │   ├── summarizer.py         # Iterative summarization
│   │   ├── followup.py           # Follow-up question generation
│   │   ├── decision.py           # LLM-based finalization decision
│   │   └── notes_generator.py    # Structured final notes
│   ├── rag/
│   │   └── vector_store.py       # FAISS + HuggingFace embeddings (singleton)
│   ├── api/
│   │   └── routes.py             # FastAPI endpoints
│   ├── utils/
│   │   ├── llm.py                # Groq ChatGroq factory
│   │   ├── json_parser.py        # Robust LLM JSON extraction
│   │   ├── session_manager.py    # JSON-file session persistence
│   │   └── pdf_exporter.py       # ReportLab PDF generation
│   └── main.py                   # FastAPI app + startup document loader
├── data/
│   ├── sample_docs/              # Pre-loaded knowledge base (6 documents)
│   │   ├── artificial_intelligence.txt
│   │   ├── machine_learning.txt
│   │   ├── large_language_models.txt
│   │   ├── python_programming.txt
│   │   ├── data_science.txt
│   │   ├── blockchain_web3.txt
│   │   └── cloud_computing.txt
│   └── faiss_index/              # Auto-generated vector index
├── sessions/                     # Auto-generated session files
├── requirements.txt
├── .env.example
└── README.md
```

---

## Setup

### 1. Clone and enter the project

```bash
cd "Research Assistant Agent"
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** On first run, the HuggingFace embedding model (`all-MiniLM-L6-v2`, ~80 MB) is downloaded automatically.

### 4. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` and set your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
MODEL_NAME=llama-3.3-70b-versatile
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
FAISS_INDEX_PATH=./data/faiss_index
MAX_ITERATIONS=2
TOP_K_DOCUMENTS=6
SESSIONS_DIR=./sessions
```

Get your free Groq API key at [console.groq.com](https://console.groq.com).

### 5. Start the server

```bash
python -m uvicorn src.main:app --reload --port 8000
```

On first startup, sample documents are automatically ingested into the FAISS vector store.

Open the interactive API docs at **http://localhost:8000/docs**

---

## API Reference

### `POST /api/v1/research`

Start a new research session or continue an existing one with follow-up answers.

**First call — start research:**

```json
{
  "topic": "Large Language Models"
}
```

**Response (`status: "needs_input"`):**

```json
{
  "session_id": "3f8a2c1d-...",
  "topic": "Large Language Models",
  "summary": "Large Language Models are AI systems trained on...",
  "notes": "",
  "follow_up_questions": [
    "Should I dive deeper into the Transformer architecture?",
    "Do you want coverage of recent models like GPT-4o and Claude 3.5?",
    "Should I include fine-tuning techniques like LoRA and RLHF?"
  ],
  "sources": ["large_language_models", "artificial_intelligence"],
  "status": "needs_input",
  "iteration": 2
}
```

**Follow-up call — provide answers to get final notes:**

```json
{
  "topic": "Large Language Models",
  "session_id": "3f8a2c1d-...",
  "user_answers": [
    "Yes, include Transformer architecture details",
    "Yes, cover GPT-4o and Claude 3.5",
    "Yes, include LoRA and RLHF"
  ]
}
```

**Response (`status: "complete"`):**

```json
{
  "session_id": "3f8a2c1d-...",
  "summary": "...",
  "notes": "## Key Concepts\n- Transformer architecture...\n## Important Points\n...",
  "follow_up_questions": [...],
  "sources": ["large_language_models", "machine_learning"],
  "status": "complete",
  "iteration": 1
}
```

---

### `POST /api/v1/ingest`

Add your own documents to the knowledge base.

```json
{
  "documents": [
    "Quantum computing uses quantum-mechanical phenomena such as superposition...",
    "The qubit is the basic unit of quantum information..."
  ],
  "sources": ["quantum_computing_intro", "quantum_computing_basics"]
}
```

---

### `GET /api/v1/session/{session_id}`

Retrieve the full state of a saved session.

---

### `GET /api/v1/sessions`

List all saved sessions with topic, status, and timestamp.

---

### `DELETE /api/v1/session/{session_id}`

Delete a session.

---

### `POST /api/v1/export/pdf/{session_id}`

Download a formatted PDF of the research session. Returns a `.pdf` file.

---

### `GET /api/v1/health`

```json
{
  "status": "ok",
  "vector_store_vectors": 312,
  "model": "llama-3.3-70b-versatile"
}
```

---

## Output Format

Final research output follows this structure:

```json
{
  "summary": "Concise multi-paragraph research summary...",
  "notes": "## Key Concepts\n...\n## Important Points\n...\n## Examples and Applications\n...\n## Technical Deep Dive\n...\n## Current Trends and Future Outlook\n...\n## Summary\n...\n## Sources\n...",
  "follow_up_questions": ["..."],
  "sources": ["source_name_1", "source_name_2"]
}
```

---

## Configuration Reference

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | *(required)* | Your Groq API key |
| `MODEL_NAME` | `llama-3.3-70b-versatile` | Groq model for all LLM calls |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | HuggingFace embedding model |
| `FAISS_INDEX_PATH` | `./data/faiss_index` | Path to persist the FAISS index |
| `MAX_ITERATIONS` | `2` | Internal retrieval loops before asking user |
| `TOP_K_DOCUMENTS` | `6` | Documents retrieved per query |
| `SESSIONS_DIR` | `./sessions` | Directory for session JSON files |

---

## Tech Stack

| Component | Technology |
|---|---|
| Workflow Orchestration | LangGraph |
| LLM Inference | Groq (`llama-3.3-70b-versatile`) |
| LLM Framework | LangChain |
| Vector Database | FAISS (via `faiss-cpu`) |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` |
| API Framework | FastAPI + Uvicorn |
| PDF Export | ReportLab |
| Session Storage | JSON files |

---

## Adding Your Own Documents

Place `.txt` files in `data/sample_docs/` before first startup — they will be ingested automatically.

Or use the `/ingest` API endpoint at runtime to add documents without restarting.

---

## Author

**Wassay Haider**


