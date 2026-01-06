"""Citation graph construction."""

import networkx as nx
from ..api.semantic_scholar import PaperDetails


class CitationGraphBuilder:
    def build(self, details: PaperDetails, max_refs: int = 10) -> nx.DiGraph:
        G = nx.DiGraph()
        
        seed = details.paper.title
        G.add_node(seed, year=details.paper.year, type="SEED")
        
        for ref in details.references[:max_refs]:
            G.add_node(ref.title, year=ref.year, type="ANCESTOR")
            G.add_edge(ref.title, seed)
        
        return G
