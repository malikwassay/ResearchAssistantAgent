from typing import TypedDict, List


class ResearchState(TypedDict):
    topic: str
    refined_queries: List[str]
    documents: List[dict]       # [{"content": str, "source": str, "score": float}]
    summary: str
    notes: str
    follow_up_questions: List[str]
    user_answers: List[str]
    finalized: bool
    iteration: int
    max_iterations: int
    sources: List[str]
    session_id: str
