# GraphRAG Research Prototype

A prototype implementation of citation-aware retrieval using graph centrality for context ranking in retrieval-augmented generation.

## Overview

This system implements a graph-based approach to academic paper retrieval and synthesis:

1. **Query Processing**: Natural language queries are optionally rewritten to technical terminology using an LLM
2. **Retrieval**: Papers are retrieved from Semantic Scholar API
3. **Graph Construction**: A citation graph is built from the seed paper's references
4. **Centrality Ranking**: Papers are ranked by degree centrality rather than keyword relevance
5. **Synthesis**: An LLM generates insights using the graph-ranked context

## Installation

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
streamlit run app.py
```

### Configuration

Create a `.env` file for API keys:

```
ASTA_OPENAI_API_KEY=sk-...
ASTA_SS_API_KEY=...
```

The system runs in demo mode without an OpenAI key.

## Project Structure

```
asta_mini/
├── api/            # Semantic Scholar client
├── graph/          # Graph construction and analysis
├── llm/            # LLM synthesis
├── prompts/        # Prompt templates
└── ui/             # Streamlit components
```

## Key Components

### Citation Graph Builder
Constructs a directed graph where nodes are papers and edges represent citation relationships.

### Graph Analyzer
Computes degree centrality to identify structurally important papers in the citation network.

### Query Rewriter
Uses LLM to translate natural language descriptions to technical terminology when initial search fails.

## Dependencies

- streamlit
- networkx
- plotly
- openai
- requests
- pydantic-settings
