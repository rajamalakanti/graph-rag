"""Prompt generation for RAG."""

from typing import Any


def build_prompt(context: list[dict[str, Any]], question: str) -> str:
    """Build a RAG prompt from citation context."""
    context_str = "\n".join(
        f"- {p['title']} ({p.get('year', 'N/A')}) [{p['role']}]"
        for p in context
    )
    
    return f"""Answer based on this context:

CONTEXT:
{context_str}

QUESTION:
{question}"""
