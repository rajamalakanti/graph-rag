"""Semantic Scholar API wrapper using direct HTTP for speed."""

from dataclasses import dataclass, field
import requests

from ..config import get_config

BASE_URL = "https://api.semanticscholar.org/graph/v1"


@dataclass
class Paper:
    paper_id: str
    title: str
    year: int | None = None
    citations: int = 0


@dataclass
class Reference:
    title: str
    year: int | None = None


@dataclass
class PaperDetails:
    paper: Paper
    references: list[Reference] = field(default_factory=list)


@dataclass
class SearchResult:
    """Result of a search, including any query rewriting that happened."""
    paper: Paper | None
    original_query: str
    rewritten_query: str | None = None  # If LLM rewrote the query


def _rewrite_query_with_llm(query: str) -> str | None:
    """Use LLM to translate natural language to technical terminology."""
    cfg = get_config()
    
    if not cfg.openai_api_key:
        return None  # Can't rewrite without API key
    
    try:
        from openai import OpenAI
        client = OpenAI(api_key=cfg.openai_api_key)
        
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{
                "role": "user",
                "content": f"""Convert this natural language description to the standard technical/scientific term used in academic papers.

Description: "{query}"

Respond with ONLY the technical term (1-5 words), nothing else. If it's already a technical term, return it unchanged."""
            }],
            max_tokens=50,
            temperature=0,
        )
        return response.choices[0].message.content.strip()
    except Exception:
        return None


class SemanticScholarClient:
    def __init__(self):
        cfg = get_config()
        self.timeout = 15
        self.headers = {}
        if cfg.ss_api_key:
            self.headers["x-api-key"] = cfg.ss_api_key
    
    def _search_api(self, query: str) -> Paper | None:
        """Raw search API call."""
        url = f"{BASE_URL}/paper/search"
        params = {
            "query": query,
            "limit": 5,
            "fields": "paperId,title,year,citationCount"
        }
        
        resp = requests.get(url, params=params, headers=self.headers, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        
        papers = data.get("data", [])
        if not papers:
            return None
        
        # Pick highest citation count
        best = max(papers, key=lambda p: p.get("citationCount") or 0)
        return Paper(
            paper_id=best["paperId"],
            title=best.get("title", "Unknown"),
            year=best.get("year"),
            citations=best.get("citationCount") or 0,
        )
    
    def search(self, query: str) -> SearchResult:
        """Search with automatic query rewriting if no results found."""
        try:
            # Try original query first
            paper = self._search_api(query)
            if paper:
                return SearchResult(paper=paper, original_query=query)
            
            # No results — try LLM rewriting
            rewritten = _rewrite_query_with_llm(query)
            if rewritten and rewritten.lower() != query.lower():
                paper = self._search_api(rewritten)
                if paper:
                    return SearchResult(paper=paper, original_query=query, rewritten_query=rewritten)
            
            # Still nothing
            return SearchResult(paper=None, original_query=query, rewritten_query=rewritten)
            
        except requests.RequestException as e:
            raise RuntimeError(f"Search failed: {e}")
    
    def get_details(self, paper_id: str) -> PaperDetails:
        """Get paper with references."""
        url = f"{BASE_URL}/paper/{paper_id}"
        params = {"fields": "paperId,title,year,references.paperId,references.title,references.year"}
        
        try:
            resp = requests.get(url, params=params, headers=self.headers, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            
            paper = Paper(
                paper_id=data["paperId"],
                title=data.get("title", "Unknown"),
                year=data.get("year"),
            )
            
            refs = []
            for r in data.get("references") or []:
                if r and r.get("title"):
                    refs.append(Reference(title=r["title"], year=r.get("year")))
            
            return PaperDetails(paper=paper, references=refs)
        except requests.RequestException as e:
            raise RuntimeError(f"Get details failed: {e}")
