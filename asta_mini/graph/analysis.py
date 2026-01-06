"""Graph analysis utilities."""

from dataclasses import dataclass
from typing import Any
import networkx as nx


@dataclass
class RankedPaper:
    title: str
    year: int | None
    role: str
    score: float


class GraphAnalyzer:
    def __init__(self, graph: nx.DiGraph):
        self.graph = graph
    
    def get_ranking(self, top_k: int = 5) -> list[RankedPaper]:
        scores = nx.degree_centrality(self.graph)
        sorted_nodes = sorted(scores.keys(), key=lambda n: scores[n], reverse=True)
        
        results = []
        for node in sorted_nodes[:top_k]:
            attrs = self.graph.nodes[node]
            results.append(RankedPaper(
                title=node,
                year=attrs.get('year'),
                role=attrs.get('type', 'UNKNOWN'),
                score=scores[node],
            ))
        return results
    
    def get_context(self, top_k: int = 5) -> list[dict[str, Any]]:
        return [
            {"title": r.title, "year": r.year, "role": r.role, "score": r.score}
            for r in self.get_ranking(top_k)
        ]
    
    def stats(self) -> dict:
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "density": round(nx.density(self.graph), 4),
        }
