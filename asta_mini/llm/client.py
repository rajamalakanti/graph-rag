"""LLM integration for synthesis step."""

from dataclasses import dataclass
from typing import Any
import time

from ..config import get_config


@dataclass
class LLMResponse:
    content: str
    model: str
    is_demo: bool
    tokens: int = 0
    latency_ms: float = 0


DEMO_RESPONSE = """Based on the citation graph analysis, the following patterns emerge:

The retrieved papers form a coherent intellectual lineage around the seed paper. Papers with higher centrality scores represent foundational or bridging works that connect multiple research threads.

Key observations:
- The seed paper builds upon established prior work visible in the reference network
- High-centrality references indicate influential contributions to the field
- The graph structure reveals the theoretical backbone of this research area

For further exploration, prioritize papers with the highest centrality scores, as these provide the most comprehensive conceptual coverage.

(Demo mode - configure ASTA_OPENAI_API_KEY for live synthesis)"""


class LLMClient:
    def __init__(self):
        self.config = get_config()
        self._client = None
    
    @property
    def is_demo(self) -> bool:
        return not self.config.openai_api_key
    
    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=self.config.openai_api_key)
        return self._client
    
    def generate(self, prompt: str) -> LLMResponse:
        if self.is_demo:
            time.sleep(0.2)
            return LLMResponse(
                content=DEMO_RESPONSE,
                model="demo",
                is_demo=True,
                tokens=len(prompt.split()) + len(DEMO_RESPONSE.split()),
            )
        
        start = time.time()
        response = self._get_client().chat.completions.create(
            model=self.config.llm_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.config.llm_temperature,
            max_tokens=self.config.llm_max_tokens,
        )
        
        return LLMResponse(
            content=response.choices[0].message.content,
            model=self.config.llm_model,
            is_demo=False,
            tokens=response.usage.total_tokens,
            latency_ms=(time.time() - start) * 1000,
        )


def synthesize(context: list[dict[str, Any]], question: str) -> LLMResponse:
    """Generate synthesis from graph-ranked context."""
    context_str = "\n".join(
        f"{i}. [{p['role']}] {p['title']} ({p.get('year', 'N/A')})"
        for i, p in enumerate(context, 1)
    )
    
    prompt = f"""Synthesize insights from these papers, which are ranked by citation graph centrality:

CONTEXT (ranked by structural importance):
{context_str}

QUERY: {question}

Provide a concise synthesis addressing the query based on the citation structure."""

    return LLMClient().generate(prompt)
