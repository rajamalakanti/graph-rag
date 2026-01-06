"""
GraphRAG Research Prototype
Citation-aware retrieval with graph centrality ranking.

Usage: streamlit run app.py
"""

import streamlit as st

from asta_mini.config import get_config
from asta_mini.api import SemanticScholarClient
from asta_mini.graph import CitationGraphBuilder, GraphAnalyzer
from asta_mini.prompts import build_prompt
from asta_mini.llm import synthesize
from asta_mini.ui import sidebar, ranking_table, graph_viz, synthesis_display


def main():
    cfg = get_config()
    st.set_page_config(page_title="GraphRAG Prototype", layout="wide")
    
    st.title("GraphRAG Research Prototype")
    st.caption("Citation-aware retrieval using graph centrality for context ranking")
    
    query, depth, run = sidebar(cfg.default_query, cfg.min_depth, cfg.max_depth, cfg.default_depth)
    
    if not run:
        st.info("Enter a research query and click **Run** to begin analysis.")
        return
    
    with st.status("Executing pipeline...", expanded=True) as status:
        try:
            # Step 1: Query and retrieval
            st.write(f"Searching Semantic Scholar for: *{query}*")
            client = SemanticScholarClient()
            result = client.search(query)
            
            if not result.paper:
                status.update(label="No results", state="error")
                msg = f"No results for '{query}'"
                if result.rewritten_query:
                    msg += f" (also tried: '{result.rewritten_query}')"
                st.error(msg)
                return
            
            if result.rewritten_query:
                st.write(f"Query rewritten: *{query}* → *{result.rewritten_query}*")
            
            seed = result.paper
            st.write(f"Seed paper: **{seed.title}** ({seed.year}, {seed.citations:,} citations)")
            
            # Step 2: Reference expansion
            st.write("Fetching reference data...")
            details = client.get_details(seed.paper_id)
            st.write(f"Retrieved {len(details.references)} references")
            
            if len(details.references) == 0:
                st.warning("No references available. Graph contains seed only.")
            
            # Step 3: Graph construction
            st.write("Constructing citation graph...")
            graph = CitationGraphBuilder().build(details, max_refs=depth)
            analyzer = GraphAnalyzer(graph)
            stats = analyzer.stats()
            st.write(f"Graph: {stats['nodes']} nodes, {stats['edges']} edges, density={stats['density']}")
            
            # Step 4: Context extraction
            context = analyzer.get_context(cfg.top_k)
            
            status.update(label="Pipeline complete", state="complete")
            
        except Exception as e:
            status.update(label="Pipeline error", state="error")
            st.error(f"Error: {str(e)}")
            st.exception(e)
            return
    
    st.divider()
    
    col1, col2 = st.columns(2)
    
    with col1:
        ranking_table([
            {"title": c["title"], "year": c["year"], "role": c["role"], "score": c["score"]} 
            for c in context
        ])
    
    with col2:
        st.subheader("Graph Visualization")
        graph_viz(graph, height=300)
    
    st.divider()
    
    st.subheader("LLM Synthesis")
    with st.spinner("Generating synthesis..."):
        prompt = build_prompt(context, query)
        response = synthesize(context, query)
    
    synthesis_display(response.content, response.is_demo, response.model, prompt)


if __name__ == "__main__":
    main()
