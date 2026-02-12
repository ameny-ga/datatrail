# DLG-DG-23 — Data Lineage Graph Analysis

## Overview

This project analyzes the **DLG-DG-23** dataset, composed of 18 Data Lineage Graphs (DLGs) spanning 3 application domains. Each DLG represents data flow and structural relationships between data assets in enterprise systems.

## Dataset Structure

| Domain | DLGs | Scale |
|--------|------|-------|
| **Cloud Infrastructure** | DLG1–DLG6 | 4 Small, 1 Medium, 1 Large |
| **Customer Service** | DLG7–DLG12 | 3 Small, 3 Medium |
| **Operation Analysis** | DLG13–DLG18 | 3 Small, 2 Medium, 1 Large |

### Node Types
- **Data Field** — A column/attribute in a data table (~93% of all nodes)
- **Data Table** — A database table or dataset (~4%)
- **Data Job** — An ETL/transformation process (~3%)

### Edge Types
- **PARENT_CHILD** — Structural relationship (e.g., Table → Field) (~90% of edges)
- **DATA_FLOW** — Data movement through a transformation job (~10%)

---

## Phase 1 – Graph Modeling

### Step 1: Parsing JSON
Each DLG is stored as two JSON files:
- `Node/DLGx-node.json` → `{"nodes": [{"asset_id": "...", "asset_type": "..."}]}`
- `Edge/DLGx-edge.json` → `{"edges": [{"relation_id": "...", "relation_type": "...", "source": "...", "target": "..."}]}`

### Step 2: Graph Construction
Each DLG is modeled as a **Directed Graph (DiGraph)** using NetworkX, where:
- Nodes carry an `asset_type` attribute
- Edges carry a `relation_type` attribute

### Step 3: Metrics Analysis

Below is a description of every metric computed for each DLG:

#### 1. **Number of Nodes** (`nodes`)
> Total count of vertices in the graph.

Represents the number of data assets (Fields, Tables, Jobs) in the lineage. A higher count indicates a more complex data ecosystem.

#### 2. **Number of Edges** (`edges`)
> Total count of directed connections between nodes.

Each edge represents either a structural relationship (PARENT_CHILD) or a data movement (DATA_FLOW). The edge-to-node ratio gives a sense of connectivity.

#### 3. **Graph Density** (`density`)
> $\text{density} = \frac{|E|}{|V| \times (|V| - 1)}$ for a directed graph.

Measures how close the graph is to being fully connected. Values near 0 indicate a **sparse graph** (typical for lineage), while values near 1 would indicate dense connectivity. All DLGs show very low density (0.00006 – 0.003), confirming they are sparse tree-like structures.

#### 4. **Average In-Degree** (`avg_in_degree`)
> $\text{avg\_in} = \frac{1}{|V|} \sum_{v \in V} \deg^{-}(v)$

Average number of incoming edges per node. In lineage graphs, this is close to 1.0 because most nodes (Data Fields) have exactly one parent. Values slightly above 1.0 indicate some nodes receive data from multiple sources (fan-in via DATA_FLOW).

#### 5. **Average Out-Degree** (`avg_out_degree`)
> $\text{avg\_out} = \frac{1}{|V|} \sum_{v \in V} \deg^{+}(v)$

Average number of outgoing edges per node. Similar to avg_in (they are equal for total edges). Slightly above 1.0 means some nodes distribute data to multiple targets.

#### 6. **Max In-Degree** (`max_in_degree`)
> $\max_{v \in V} \deg^{-}(v)$

The node receiving the most incoming edges. High values (e.g., 19) indicate **data convergence points** — nodes where multiple data flows merge (e.g., a consolidated table).

#### 7. **Max Out-Degree** (`max_out_degree`)
> $\max_{v \in V} \deg^{+}(v)$

The node with the most outgoing edges. Very high values (e.g., 238 in DLG11) typically represent **Data Tables** with many child fields (PARENT_CHILD) or **Data Jobs** distributing to many targets.

#### 8. **Weakly Connected Components** (`WCC`)
> Number of weakly connected components (ignoring edge direction).

A WCC count of 1 means the entire graph is **connected** — every node is reachable from every other node (ignoring direction). All 18 DLGs have WCC = 1, meaning each lineage graph forms a single connected ecosystem.

#### 9. **Largest Component Size** (`largest_component_size`)
> Number of nodes in the largest weakly connected component.

Since all DLGs have WCC = 1, this equals the total node count. This confirms no isolated subgraphs exist.

#### 10. **Is DAG** (`is_dag`)
> Whether the graph is a Directed Acyclic Graph (no cycles).

- **DAG = Yes** (16/18 DLGs): The data flows in one direction without circular dependencies — a healthy property for data lineage.
- **DAG = No** (DLG7, DLG18): These contain cycles, which may indicate circular data dependencies or feedback loops that deserve investigation.

---

## Metrics Summary Table

| DLG | Domain | Scale | Nodes | Edges | Density | Avg In | Max In | Max Out | WCC | DAG |
|-----|--------|-------|------:|------:|--------:|-------:|-------:|--------:|----:|-----|
| DLG1 | Cloud Infra | Small | 298 | 298 | 0.003367 | 1.00 | 3 | 34 | 1 | Yes |
| DLG2 | Cloud Infra | Small | 464 | 467 | 0.002174 | 1.01 | 7 | 59 | 1 | Yes |
| DLG3 | Cloud Infra | Small | 603 | 610 | 0.001680 | 1.01 | 4 | 59 | 1 | Yes |
| DLG4 | Cloud Infra | Small | 415 | 414 | 0.002410 | 1.00 | 6 | 53 | 1 | Yes |
| DLG5 | Cloud Infra | Medium | 1,299 | 1,351 | 0.000801 | 1.04 | 9 | 75 | 1 | Yes |
| DLG6 | Cloud Infra | Large | 13,840 | 14,325 | 0.000075 | 1.04 | 19 | 205 | 1 | Yes |
| DLG7 | Customer Svc | Small | 574 | 574 | 0.001745 | 1.00 | 14 | 44 | 1 | **No** |
| DLG8 | Customer Svc | Small | 546 | 548 | 0.001842 | 1.00 | 3 | 149 | 1 | Yes |
| DLG9 | Customer Svc | Small | 756 | 771 | 0.001351 | 1.02 | 5 | 95 | 1 | Yes |
| DLG10 | Customer Svc | Medium | 5,378 | 5,555 | 0.000192 | 1.03 | 19 | 205 | 1 | Yes |
| DLG11 | Customer Svc | Medium | 2,024 | 2,030 | 0.000496 | 1.00 | 7 | 238 | 1 | Yes |
| DLG12 | Customer Svc | Medium | 5,645 | 5,802 | 0.000182 | 1.03 | 19 | 183 | 1 | Yes |
| DLG13 | Op Analysis | Medium | 2,157 | 2,211 | 0.000475 | 1.03 | 11 | 136 | 1 | Yes |
| DLG14 | Op Analysis | Small | 453 | 452 | 0.002208 | 1.00 | 12 | 24 | 1 | Yes |
| DLG15 | Op Analysis | Small | 558 | 563 | 0.001811 | 1.01 | 13 | 52 | 1 | Yes |
| DLG16 | Op Analysis | Medium | 5,574 | 5,876 | 0.000189 | 1.05 | 17 | 115 | 1 | Yes |
| DLG17 | Op Analysis | Small | 651 | 652 | 0.001541 | 1.00 | 4 | 152 | 1 | Yes |
| DLG18 | Op Analysis | Large | 17,085 | 17,720 | 0.000061 | 1.04 | 19 | 205 | 1 | **No** |

---

## Visualizations

Generated charts are saved in the `graphs/` folder:

### Per-DLG Graph Visualizations
- `DLG{x}-graph.png` — Network visualization for each small-scale DLG

### Metrics Charts
- `metrics_nodes_edges.png` — Bar chart comparing nodes and edges per DLG
- `metrics_density.png` — Density comparison across DLGs
- `metrics_degree.png` — Max in/out degree per DLG
- `metrics_node_types.png` — Node type distribution per domain
- `metrics_edge_types.png` — Edge type distribution per domain
- `metrics_dag_status.png` — DAG status overview

---

## Phase 2 – Graph Intelligence

### Step 1: Node Embeddings (Node2Vec)
Each small-scale DLG is embedded into a 64-dimensional vector space using Node2Vec:
- **Walk parameters**: `walk_length=30`, `num_walks=50`, `p=1`, `q=0.5`
- **Training**: `window=10`, `epochs=10`
- Embeddings capture structural proximity in the lineage graph.

### Step 2: Embedding Visualization (t-SNE)
Embeddings are projected to 2D via t-SNE, colored by node type (Data Field / Data Table / Data Job), revealing structural clusters.

### Step 3: Link Prediction
A **Random Forest Classifier** (`n_estimators=200, max_depth=15`) predicts missing edges using:
- **Embedding operators**: Hadamard, L1, L2, Average
- **Structural features**: cosine similarity, degrees, common neighbors, Jaccard coefficient, type encoding

Output per DLG: ROC curve (`{DLG}-roc.png`), confusion matrix (`{DLG}-confusion.png`), t-SNE plot (`{DLG}-embeddings.png`).

---

## Phase 3 – Graph RAG (Retrieval-Augmented Generation)

### Step 1: Subgraph Extraction
Given a query node, extract its **k-hop neighborhood** (k=2) by traversing both upstream (predecessors) and downstream (successors) in the directed graph. This captures the full lineage context around any data asset.

- Automatically selects interesting query nodes per DLG:
  - **Hub table** — Data Table with highest out-degree
  - **Most connected Data Job** — transformation process with most connections
  - **Data Field in DATA_FLOW** — field involved in transformation pipelines

### Step 2: Textual Transformation
Each extracted subgraph is converted into a **structured natural language description** including:
- Node inventory grouped by type (Data Table, Data Job, Data Field)
- PARENT_CHILD hierarchy descriptions
- DATA_FLOW relationship paths (source → transformation → target)
- Upstream/downstream lineage direction summary
- End-to-end data flow path tracing

### Step 3: LLM Integration (RAG Prompt Engineering)
The textual context is injected into a **Retrieval-Augmented Generation prompt** with:
- System instruction: Data Lineage Expert AI role
- Context block: extracted lineage data
- Question: auto-generated based on query node type
- Output instructions: strict context-based answering

Sample questions generated per query type:
- **Data Table**: "What fields belong to this table?", "Does it receive data from Data Jobs?"
- **Data Job**: "What sources does this job read from?", "Describe the transformation pipeline."
- **Data Field**: "Which table does this field belong to?", "Trace its lineage to source."

### Results Summary

| DLG | Query Type | Subgraph Nodes | Context (chars) | Prompts |
|-----|------------|---------------:|----------------:|--------:|
| DLG1 | Data Table | 38 | 2,988 | 4 |
| DLG1 | Data Job | 21 | 2,303 | 4 |
| DLG2 | Data Table | 64 | 3,125 | 4 |
| DLG3 | Data Table | 61 | 2,995 | 4 |
| DLG4 | Data Table | 59 | 4,006 | 4 |
| DLG7 | Data Table | 47 | 3,047 | 4 |
| DLG8 | Data Table | 157 | 4,904 | 4 |
| DLG9 | Data Table | 102 | 3,519 | 4 |
| DLG14 | Data Table | 40 | 5,144 | 4 |
| DLG15 | Data Table | 54 | 2,732 | 4 |
| DLG17 | Data Table | 162 | 5,267 | 4 |

**Total: 80 RAG prompts** saved in `graphs/rag_prompts/`.

---

## Phase 4 – Fine-tuning & Évaluation

### Step 1: QA Dataset Generation (`generate_qa_dataset.py`)
Generates a domain-specific Question-Answer dataset from the 18 DLGs using a multi-LLM pipeline:

- **Context Generation**: Uses **Faker** to assign realistic domain-specific names to graph assets (tables, fields, jobs), then builds textual descriptions of each DLG's structure, data flows, and topology.
- **Question Categories** (7 types per DLG):
  - `structure` — Graph structure and node types
  - `topology` — DAG properties, connected components, hub nodes
  - `table_lineage` — Table-to-table relationships and parent-child hierarchies
  - `data_flow` — ETL pipelines and data movement paths
  - `impact` — Impact analysis (upstream/downstream propagation)
  - `quality` — Data quality and governance questions
  - `domain` — Domain-specific terminology and context
- **Answer Generation**: Multi-LLM rotation (Groq `llama-3.1-8b-instant` + Gemini `gemini-2.0-flash`) with automatic failover, rate limiting, and exponential backoff.

**Output**: `qa_dataset.jsonl` (111 entries)

| Statistic | Value |
|-----------|-------|
| Total QA Entries | 111 |
| Avg Answer Length | 1,461 chars |
| Avg Context Length | 7,503 chars |
| Domains Covered | 3 (Cloud Infrastructure, Customer Service, Operation Analysis) |
| DLGs Covered | All 18 |
| Question Categories | 7 |



---

## Visualizations

Generated charts are saved in the `graphs/` folder:

### Phase 1 — Per-DLG Graph Visualizations
- `DLG{x}-graph.png` — Network visualization for each small-scale DLG

### Phase 1 — Metrics Charts
- `metrics_nodes_edges.png` — Bar chart comparing nodes and edges per DLG
- `metrics_density.png` — Density comparison across DLGs
- `metrics_degree.png` — Max in/out degree per DLG
- `metrics_node_types.png` — Node type distribution per domain
- `metrics_edge_types.png` — Edge type distribution per domain
- `metrics_dag_status.png` — DAG status overview

### Phase 2 — Intelligence Charts
- `{DLG}-embeddings.png` — t-SNE embedding visualization per DLG
- `{DLG}-roc.png` — ROC curve for link prediction
- `{DLG}-confusion.png` — Confusion matrix for link prediction
- `phase2_summary.png` — Link prediction metrics comparison

### Phase 3 — Graph RAG Charts
- `{DLG}-rag-subgraph-{id}.png` — Extracted subgraph visualization per query
- `phase3_rag_summary.png` — Subgraph sizes comparison across queries
- `rag_prompts/{DLG}-query{i}-q{j}-{id}.txt` — Generated RAG prompts



---

## Project Phases

| Phase | Description | Status |
|-------|-------------|--------|
| **Phase 1** | Graph Modeling (Parsing, Construction, Metrics) | ✅ Complete |
| **Phase 2** | Graph Intelligence (Embeddings, Relation Prediction) | ✅ Complete |
| **Phase 3** | Graph RAG (Subgraph Extraction, LLM Integration) | ✅ Complete |
| **Phase 4** | QA Dataset Generation | ✅ Complete |

---

## How to Run

```bash
# Create virtual environment
python -m venv .venv
.venv\Scripts\activate

# Install dependencies
pip install networkx matplotlib scipy node2vec scikit-learn gensim
pip install faker groq google-generativeai
pip install rouge-score nltk

# Run Phase 1 — Graph Modeling
python main.py

# Run Phase 1 — Charts
python generate_charts.py

# Run Phase 2 — Graph Intelligence
python phase2_intelligence.py

# Run Phase 3 — Graph RAG
python phase3_graph_rag.py

# Run Phase 4 — QA Dataset Generation
python generate_qa_dataset.py


```