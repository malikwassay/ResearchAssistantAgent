import json
import logging
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_SESSIONS_DIR = Path(os.getenv("SESSIONS_DIR", "./sessions"))


def _ensure_dir() -> None:
    _SESSIONS_DIR.mkdir(parents=True, exist_ok=True)


def create_session_id() -> str:
    return str(uuid.uuid4())


def save_session(session_id: str, state: dict) -> None:
    _ensure_dir()
    # State may contain non-serialisable objects; convert safely
    safe_state = _make_serialisable(state)
    payload = {
        "id": session_id,
        "updated_at": datetime.utcnow().isoformat(),
        "state": safe_state,
    }
    path = _SESSIONS_DIR / f"{session_id}.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.debug("Session %s saved.", session_id)


def load_session(session_id: str) -> Optional[dict]:
    path = _SESSIONS_DIR / f"{session_id}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.error("Failed to load session %s: %s", session_id, exc)
        return None


def list_sessions() -> list[dict]:
    _ensure_dir()
    sessions = []
    for f in sorted(_SESSIONS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            sessions.append(
                {
                    "id": data.get("id", f.stem),
                    "topic": data.get("state", {}).get("topic", ""),
                    "status": "complete" if data.get("state", {}).get("finalized") else "needs_input",
                    "updated_at": data.get("updated_at", ""),
                }
            )
        except Exception:
            continue
    return sessions


def delete_session(session_id: str) -> bool:
    path = _SESSIONS_DIR / f"{session_id}.json"
    if path.exists():
        path.unlink()
        return True
    return False


def _make_serialisable(obj):
    """Recursively convert non-JSON-serialisable values to strings."""
    if isinstance(obj, dict):
        return {k: _make_serialisable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_make_serialisable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)
