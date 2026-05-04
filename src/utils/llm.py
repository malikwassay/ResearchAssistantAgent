import os
from langchain_groq import ChatGroq


def get_llm(temperature: float = 0.3) -> ChatGroq:
    """Return a configured Groq ChatGroq instance."""
    return ChatGroq(
        model=os.getenv("MODEL_NAME", "llama-3.3-70b-versatile"),
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=temperature,
        max_tokens=4096,
    )
