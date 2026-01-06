"""Streamlit UI components for the research prototype."""

from typing import Any
import streamlit as st
import networkx as nx
import plotly.graph_objects as go


def sidebar(default_query: str, min_depth: int, max_depth: int, default_depth: int):
    """Sidebar configuration panel."""
    with st.sidebar:
        st.header("Parameters")
        query = st.text_input("Query", value=default_query)
        depth = st.slider("Max References", min_depth, max_depth, default_depth)
        run = st.button("Run", type="primary", use_container_width=True)
        return query, depth, run


def ranking_table(ranking: list[dict[str, Any]]):
    """Display centrality-ranked papers."""
    st.subheader("Centrality Rankings")
    data = [
        {
            "Rank": i + 1,
            "Type": r["role"], 
            "Title": r["title"], 
            "Year": r.get("year") or "—", 
            "Score": f"{r['score']:.4f}"
        }
        for i, r in enumerate(ranking)
    ]
    st.dataframe(data, hide_index=True, use_container_width=True)


def graph_viz(G: nx.DiGraph, height: int = 400):
    """Citation network visualization."""
    if G.number_of_nodes() == 0:
        st.caption("No graph data")
        return
    
    pos = nx.spring_layout(G, k=2, seed=42)
    
    edge_x, edge_y = [], []
    for e in G.edges():
        x0, y0 = pos[e[0]]
        x1, y1 = pos[e[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
    
    node_x, node_y, colors, sizes, labels = [], [], [], [], []
    for n in G.nodes():
        x, y = pos[n]
        node_x.append(x)
        node_y.append(y)
        
        node_type = G.nodes[n].get('type', '')
        is_seed = node_type == 'SEED'
        colors.append('#1e40af' if is_seed else '#6b7280')
        sizes.append(18 if is_seed else 10)
        labels.append(f"{n[:50]}{'...' if len(n) > 50 else ''} ({G.nodes[n].get('year', '?')})")
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=edge_x, y=edge_y, 
        mode='lines', 
        line=dict(width=0.8, color='#d1d5db'), 
        hoverinfo='none'
    ))
    fig.add_trace(go.Scatter(
        x=node_x, y=node_y, 
        mode='markers', 
        marker=dict(size=sizes, color=colors),
        hovertext=labels, 
        hoverinfo='text'
    ))
    fig.update_layout(
        showlegend=False, 
        height=height, 
        margin=dict(l=5, r=5, t=5, b=5),
        xaxis=dict(visible=False), 
        yaxis=dict(visible=False),
        plot_bgcolor='white'
    )
    st.plotly_chart(fig, use_container_width=True)


def synthesis_display(content: str, is_demo: bool, model: str = "", prompt: str = ""):
    """Display synthesis output with prompt reference."""
    tab1, tab2 = st.tabs(["Output", "Prompt"])
    
    with tab1:
        if is_demo:
            st.caption("Demo mode (no API key configured)")
        else:
            st.caption(f"Model: {model}")
        st.markdown(content)
    
    with tab2:
        st.code(prompt, language="text")
