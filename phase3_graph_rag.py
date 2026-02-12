"""
==========================================================================
  PHASE 3 — Graph RAG (Retrieval-Augmented Generation)
==========================================================================

This script implements a Graph RAG pipeline for the DLG-DG-23 dataset:

  Step 1: Subgraph Extraction
    - Given a query node (by asset_id or asset_type), extract its k-hop
      neighborhood subgraph (ancestors, descendants, siblings).

  Step 2: Textual Transformation
    - Convert each extracted subgraph into a structured natural language
      description suitable for use as LLM context.

  Step 3: LLM Integration (Prompt Engineering)
    - Build a Retrieval-Augmented Generation prompt that injects the
      subgraph context into a question-answering template.
    - Supports optional local LLM call via the `transformers` library,
      or outputs the prompt for use with any external LLM API.

  Step 4: Demonstration & Evaluation
    - Run sample queries across multiple DLGs and save the generated
      prompts as .txt files + a summary visualization.

Author: Auto-generated for DLG-DG-23 Challenge
Dependencies: networkx, matplotlib, numpy
Optional: transformers, torch (for local LLM inference)
==========================================================================
"""

import json
import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for PNG rendering
import matplotlib.pyplot as plt


# ========================================================================
# CONFIGURATION
# ========================================================================

# --- Domain mapping (same as Phase 1 & 2) ---
DOMAINS = {
    "Cloud Infrastructure": ["DLG1", "DLG2", "DLG3", "DLG4", "DLG5", "DLG6"],
    "Customer Service":     ["DLG7", "DLG8", "DLG9", "DLG10", "DLG11", "DLG12"],
    "Operation Analysis":   ["DLG13", "DLG14", "DLG15", "DLG16", "DLG17", "DLG18"],
}

# --- Scale mapping (Small / Medium / Large) ---
SCALE = {
    "DLG1": "Small", "DLG2": "Small", "DLG3": "Small", "DLG4": "Small",
    "DLG5": "Medium", "DLG6": "Large",
    "DLG7": "Small", "DLG8": "Small", "DLG9": "Small",
    "DLG10": "Medium", "DLG11": "Medium", "DLG12": "Medium",
    "DLG13": "Medium", "DLG14": "Small", "DLG15": "Small",
    "DLG16": "Medium", "DLG17": "Small", "DLG18": "Large",
}

# --- Subgraph extraction parameters ---
K_HOPS = 2              # Number of hops for neighborhood extraction
MAX_SUBGRAPH_NODES = 200  # Safety limit to prevent oversized context

# --- Process only Small-scale DLGs for demo (fast computation) ---
SMALL_DLGS = sorted([d for d, s in SCALE.items() if s == "Small"])

# --- Output directories ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "graphs")
PROMPTS_DIR = os.path.join(BASE_DIR, "graphs", "rag_prompts")


# ========================================================================
# UTILITY — Dark-theme plot styling (consistent with Phase 1 & 2)
# ========================================================================

def dark_style(fig, ax):
    """Apply dark background theme to matplotlib figure and axes."""
    fig.patch.set_facecolor("#1E1E1E")
    ax.set_facecolor("#1E1E1E")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    for spine in ax.spines.values():
        spine.set_color("#555555")


def get_domain(dlg_name):
    """Return the domain name for a given DLG identifier."""
    for domain, dlg_list in DOMAINS.items():
        if dlg_name in dlg_list:
            return domain
    return "Unknown"


# ========================================================================
# DATA LOADING — with existence checks
# ========================================================================

def check_data_exists(base_dir):
    """
    Verify that the Node/ and Edge/ directories exist and contain
    the expected JSON files. Prints a detailed status report.

    Returns:
        bool: True if all required data files are found, False otherwise.
    """
    print("\n  [DATA CHECK] Verifying dataset integrity...")

    node_dir = os.path.join(base_dir, "Node")
    edge_dir = os.path.join(base_dir, "Edge")

    # Check directories exist
    node_dir_exists = os.path.isdir(node_dir)
    edge_dir_exists = os.path.isdir(edge_dir)

    if not node_dir_exists:
        print(f"    ✗ Node directory NOT FOUND: {node_dir}")
    else:
        print(f"    ✓ Node directory found: {node_dir}")

    if not edge_dir_exists:
        print(f"    ✗ Edge directory NOT FOUND: {edge_dir}")
    else:
        print(f"    ✓ Edge directory found: {edge_dir}")

    if not node_dir_exists or not edge_dir_exists:
        print("    ✗ CRITICAL: Missing data directories. Cannot proceed.")
        return False

    # Check each DLG file pair
    all_found = True
    missing_files = []
    found_count = 0

    for i in range(1, 19):
        dlg = f"DLG{i}"
        node_file = os.path.join(node_dir, f"{dlg}-node.json")
        edge_file = os.path.join(edge_dir, f"{dlg}-edge.json")

        node_ok = os.path.isfile(node_file)
        edge_ok = os.path.isfile(edge_file)

        if node_ok and edge_ok:
            found_count += 1
        else:
            all_found = False
            if not node_ok:
                missing_files.append(f"{dlg}-node.json")
            if not edge_ok:
                missing_files.append(f"{dlg}-edge.json")

    print(f"    {'✓' if all_found else '✗'} DLG file pairs: {found_count}/18 complete")

    if missing_files:
        print(f"    ✗ Missing files: {', '.join(missing_files)}")

    print(f"    {'✓' if all_found else '⚠'} Data check: {'PASSED' if all_found else 'PARTIAL — some files missing'}")
    return all_found


def load_and_build(base_dir, dlg_name):
    """
    Load a single DLG from its node/edge JSON files and build a
    NetworkX DiGraph.

    Each node gets an 'asset_type' attribute (Data Field, Data Table, Data Job).
    Each edge gets a 'relation_type' attribute (PARENT_CHILD, DATA_FLOW).

    Args:
        base_dir (str): Root directory containing Node/ and Edge/ folders.
        dlg_name (str): DLG identifier, e.g., "DLG1".

    Returns:
        nx.DiGraph or None: The constructed graph, or None if files missing.
    """
    node_path = os.path.join(base_dir, "Node", f"{dlg_name}-node.json")
    edge_path = os.path.join(base_dir, "Edge", f"{dlg_name}-edge.json")

    # --- Data existence check ---
    if not os.path.isfile(node_path):
        print(f"    ✗ Node file not found: {node_path}")
        return None
    if not os.path.isfile(edge_path):
        print(f"    ✗ Edge file not found: {edge_path}")
        return None

    # --- Load JSON ---
    with open(node_path, 'r', encoding='utf-8') as f:
        raw_nodes = json.load(f)
    with open(edge_path, 'r', encoding='utf-8') as f:
        raw_edges = json.load(f)

    # Handle nested JSON structure: {"nodes": [...]} / {"edges": [...]}
    nodes = raw_nodes.get("nodes", []) if isinstance(raw_nodes, dict) else raw_nodes
    edges = raw_edges.get("edges", []) if isinstance(raw_edges, dict) else raw_edges

    # --- Validate data content ---
    if not nodes:
        print(f"    ⚠ {dlg_name}: Node file is empty or has no 'nodes' key.")
        return None
    if not edges:
        print(f"    ⚠ {dlg_name}: Edge file is empty or has no 'edges' key.")
        return None

    # --- Build directed graph ---
    G = nx.DiGraph()
    for n in nodes:
        G.add_node(n["asset_id"], asset_type=n.get("asset_type", "Unknown"))
    for e in edges:
        G.add_edge(e["source"], e["target"],
                    relation_type=e.get("relation_type", "Unknown"),
                    relation_id=e.get("relation_id", ""))

    return G


# ========================================================================
# STEP 1: SUBGRAPH EXTRACTION
# ========================================================================

def extract_khop_subgraph(G, query_node, k=K_HOPS, max_nodes=MAX_SUBGRAPH_NODES):
    """
    Extract a k-hop neighborhood subgraph around a query node.

    The extraction follows edges in BOTH directions (ancestors + descendants)
    to capture the full lineage context of the query node.

    Algorithm:
      1. Start from query_node
      2. BFS outward for k hops following successors (downstream)
      3. BFS outward for k hops following predecessors (upstream)
      4. Union all discovered nodes
      5. Induce a subgraph from the original graph on those nodes

    Args:
        G (nx.DiGraph): The full DLG graph.
        query_node (str): The asset_id of the node to query.
        k (int): Number of hops to explore in each direction.
        max_nodes (int): Safety limit on subgraph size.

    Returns:
        nx.DiGraph: The induced subgraph, or None if query_node not in G.
        dict: Metadata — hop distances, direction info.
    """
    # --- Check that query node exists in the graph ---
    if query_node not in G:
        return None, {"error": f"Node '{query_node}' not found in graph."}

    # --- BFS to collect k-hop neighbors ---
    neighborhood = {query_node}  # Start set includes the query itself
    node_info = {query_node: {"hop": 0, "direction": "center"}}

    # Downstream (successors): follow edges forward
    frontier = {query_node}
    for hop in range(1, k + 1):
        next_frontier = set()
        for node in frontier:
            for succ in G.successors(node):
                if succ not in neighborhood:
                    neighborhood.add(succ)
                    next_frontier.add(succ)
                    node_info[succ] = {"hop": hop, "direction": "downstream"}
        frontier = next_frontier
        # Safety: stop if subgraph is getting too large
        if len(neighborhood) > max_nodes:
            break

    # Upstream (predecessors): follow edges backward
    frontier = {query_node}
    for hop in range(1, k + 1):
        next_frontier = set()
        for node in frontier:
            for pred in G.predecessors(node):
                if pred not in neighborhood:
                    neighborhood.add(pred)
                    next_frontier.add(pred)
                    # Only update if not already discovered at a closer hop
                    if pred not in node_info:
                        node_info[pred] = {"hop": hop, "direction": "upstream"}
        frontier = next_frontier
        if len(neighborhood) > max_nodes:
            break

    # --- Induce subgraph on collected nodes ---
    subgraph = G.subgraph(neighborhood).copy()

    # --- Build metadata ---
    metadata = {
        "query_node": query_node,
        "query_type": G.nodes[query_node].get("asset_type", "Unknown"),
        "k_hops": k,
        "subgraph_nodes": subgraph.number_of_nodes(),
        "subgraph_edges": subgraph.number_of_edges(),
        "original_nodes": G.number_of_nodes(),
        "original_edges": G.number_of_edges(),
        "truncated": len(neighborhood) > max_nodes,
        "node_info": node_info,
    }

    return subgraph, metadata


def select_query_nodes(G, dlg_name, num_queries=3):
    """
    Automatically select interesting query nodes for demonstration.

    Strategy:
      - Pick 1 Data Table with highest out-degree (hub table)
      - Pick 1 Data Job (if any exist)
      - Pick 1 Data Field connected to a Data Job via DATA_FLOW

    Args:
        G (nx.DiGraph): The DLG graph.
        dlg_name (str): DLG identifier for logging.
        num_queries (int): Max number of queries to generate.

    Returns:
        list[dict]: Each dict has {node_id, asset_type, reason}.
    """
    queries = []

    # --- Query 1: Hub table (Data Table with highest out-degree) ---
    tables = [(n, G.out_degree(n)) for n, d in G.nodes(data=True)
              if d.get("asset_type") == "Data Table"]
    if tables:
        # Sort by out-degree descending, pick the top one
        tables.sort(key=lambda x: x[1], reverse=True)
        hub_table = tables[0][0]
        queries.append({
            "node_id": hub_table,
            "asset_type": "Data Table",
            "reason": f"Hub table (out-degree={tables[0][1]})"
        })

    # --- Query 2: A Data Job node (transformation process) ---
    jobs = [n for n, d in G.nodes(data=True) if d.get("asset_type") == "Data Job"]
    if jobs:
        # Pick the job with the most connections (in + out)
        jobs_sorted = sorted(jobs, key=lambda n: G.degree(n), reverse=True)
        queries.append({
            "node_id": jobs_sorted[0],
            "asset_type": "Data Job",
            "reason": f"Most connected Data Job (degree={G.degree(jobs_sorted[0])})"
        })

    # --- Query 3: A Data Field involved in DATA_FLOW ---
    flow_fields = []
    for u, v, edata in G.edges(data=True):
        if edata.get("relation_type") == "DATA_FLOW":
            u_type = G.nodes[u].get("asset_type", "")
            v_type = G.nodes[v].get("asset_type", "")
            if u_type == "Data Field":
                flow_fields.append(u)
            if v_type == "Data Field":
                flow_fields.append(v)
    if flow_fields:
        # Pick the field with the most DATA_FLOW connections
        field_counts = {}
        for f in flow_fields:
            field_counts[f] = field_counts.get(f, 0) + 1
        best_field = max(field_counts, key=field_counts.get)
        queries.append({
            "node_id": best_field,
            "asset_type": "Data Field",
            "reason": f"Data Field in DATA_FLOW (flow_edges={field_counts[best_field]})"
        })

    return queries[:num_queries]


# ========================================================================
# STEP 2: TEXTUAL TRANSFORMATION
# ========================================================================

def subgraph_to_text(G_sub, metadata, dlg_name):
    """
    Convert an extracted subgraph into a structured natural language
    description suitable for LLM context.

    The text includes:
      - Header: DLG identity, domain, query node info
      - Lineage summary: upstream/downstream counts
      - Node inventory: grouped by type with their connections
      - Edge descriptions: natural language for each relationship
      - Data flow paths: traced end-to-end if DATA_FLOW edges exist

    Args:
        G_sub (nx.DiGraph): The extracted subgraph.
        metadata (dict): Extraction metadata (query node, hops, etc.).
        dlg_name (str): DLG identifier.

    Returns:
        str: Structured natural language description of the subgraph.
    """
    query_node = metadata["query_node"]
    query_type = metadata["query_type"]
    domain = get_domain(dlg_name)
    node_info = metadata.get("node_info", {})

    lines = []

    # ---- HEADER ----
    lines.append(f"=== Data Lineage Context for {dlg_name} ===")
    lines.append(f"Domain: {domain}")
    lines.append(f"Scale: {SCALE.get(dlg_name, 'Unknown')}")
    lines.append(f"Query Node: {query_node}")
    lines.append(f"Query Node Type: {query_type}")
    lines.append(f"Extraction Radius: {metadata['k_hops']} hops")
    lines.append(f"Subgraph Size: {metadata['subgraph_nodes']} nodes, "
                 f"{metadata['subgraph_edges']} edges")
    if metadata.get("truncated"):
        lines.append(f"⚠ Subgraph was truncated at {MAX_SUBGRAPH_NODES} nodes.")
    lines.append("")

    # ---- NODE INVENTORY (grouped by type) ----
    lines.append("--- Node Inventory ---")
    type_groups = {}
    for node, ndata in G_sub.nodes(data=True):
        t = ndata.get("asset_type", "Unknown")
        type_groups.setdefault(t, []).append(node)

    for asset_type in ["Data Table", "Data Job", "Data Field"]:
        node_list = type_groups.get(asset_type, [])
        if node_list:
            lines.append(f"\n  {asset_type} ({len(node_list)} nodes):")
            for node in node_list[:30]:  # Limit to avoid very long output
                direction = node_info.get(node, {}).get("direction", "?")
                hop = node_info.get(node, {}).get("hop", "?")
                in_deg = G_sub.in_degree(node)
                out_deg = G_sub.out_degree(node)
                marker = " ★" if node == query_node else ""
                lines.append(
                    f"    - {node[:12]}...  "
                    f"[{direction}, hop={hop}, in={in_deg}, out={out_deg}]{marker}"
                )
            if len(node_list) > 30:
                lines.append(f"    ... and {len(node_list) - 30} more {asset_type} nodes.")
    lines.append("")

    # ---- LINEAGE RELATIONSHIPS ----
    lines.append("--- Lineage Relationships ---")

    # Group edges by type
    parent_child_edges = []
    data_flow_edges = []
    for u, v, edata in G_sub.edges(data=True):
        rtype = edata.get("relation_type", "Unknown")
        if rtype == "PARENT_CHILD":
            parent_child_edges.append((u, v))
        elif rtype == "DATA_FLOW":
            data_flow_edges.append((u, v))

    # Describe PARENT_CHILD relationships as natural language
    lines.append(f"\n  PARENT_CHILD relationships ({len(parent_child_edges)}):")
    # Group by parent for cleaner output
    parent_groups = {}
    for u, v in parent_child_edges:
        parent_groups.setdefault(u, []).append(v)

    shown = 0
    for parent, children in sorted(parent_groups.items(),
                                    key=lambda x: len(x[1]), reverse=True):
        if shown >= 10:
            remaining = len(parent_groups) - 10
            lines.append(f"    ... and {remaining} more parent nodes.")
            break
        parent_type = G_sub.nodes[parent].get("asset_type", "?")
        child_types = [G_sub.nodes[c].get("asset_type", "?") for c in children]
        lines.append(
            f"    {parent_type} ({parent[:12]}...) is parent of "
            f"{len(children)} children: "
            f"{', '.join(set(child_types))}"
        )
        shown += 1

    # Describe DATA_FLOW relationships
    lines.append(f"\n  DATA_FLOW relationships ({len(data_flow_edges)}):")
    if data_flow_edges:
        for i, (u, v) in enumerate(data_flow_edges[:15]):
            u_type = G_sub.nodes[u].get("asset_type", "?")
            v_type = G_sub.nodes[v].get("asset_type", "?")
            lines.append(
                f"    {u_type} ({u[:12]}...) → "
                f"{v_type} ({v[:12]}...)"
            )
        if len(data_flow_edges) > 15:
            lines.append(f"    ... and {len(data_flow_edges) - 15} more DATA_FLOW edges.")
    else:
        lines.append("    (No DATA_FLOW edges in this subgraph)")
    lines.append("")

    # ---- UPSTREAM / DOWNSTREAM SUMMARY ----
    lines.append("--- Lineage Direction Summary ---")
    upstream = [n for n, info in node_info.items()
                if info.get("direction") == "upstream"]
    downstream = [n for n, info in node_info.items()
                  if info.get("direction") == "downstream"]
    lines.append(f"  Upstream (data sources): {len(upstream)} nodes")
    lines.append(f"  Downstream (data targets): {len(downstream)} nodes")
    lines.append(f"  Center (query node): 1")
    lines.append("")

    # ---- DATA FLOW PATHS (if any) ----
    if data_flow_edges:
        lines.append("--- Data Flow Paths ---")
        # Trace paths through DATA_FLOW edges from sources to sinks
        flow_subgraph = nx.DiGraph()
        for u, v in data_flow_edges:
            flow_subgraph.add_node(u, asset_type=G_sub.nodes[u].get("asset_type", "?"))
            flow_subgraph.add_node(v, asset_type=G_sub.nodes[v].get("asset_type", "?"))
            flow_subgraph.add_edge(u, v)

        # Find source nodes (no incoming DATA_FLOW) and sink nodes (no outgoing)
        sources = [n for n in flow_subgraph if flow_subgraph.in_degree(n) == 0]
        sinks = [n for n in flow_subgraph if flow_subgraph.out_degree(n) == 0]

        path_count = 0
        for src in sources[:5]:
            for sink in sinks[:5]:
                try:
                    paths = list(nx.all_simple_paths(flow_subgraph, src, sink, cutoff=5))
                    for path in paths[:3]:
                        path_desc = " → ".join(
                            f"{G_sub.nodes[n].get('asset_type', '?')}({n[:8]}...)"
                            for n in path
                        )
                        lines.append(f"  Path: {path_desc}")
                        path_count += 1
                        if path_count >= 10:
                            break
                except nx.NetworkXNoPath:
                    pass
                if path_count >= 10:
                    break
            if path_count >= 10:
                break
        if path_count == 0:
            lines.append("  (No complete source→sink data flow paths found)")
        lines.append("")

    return "\n".join(lines)


# ========================================================================
# STEP 3: LLM INTEGRATION (Prompt Engineering / RAG)
# ========================================================================

def build_rag_prompt(context_text, question, dlg_name):
    """
    Build a Retrieval-Augmented Generation prompt that injects the
    graph context before the user question.

    The prompt follows a standard RAG template:
      - System instruction defining the assistant's role
      - Context block with the extracted lineage data
      - User question
      - Output formatting instructions

    Args:
        context_text (str): The textual transformation of the subgraph.
        question (str): The user's question about the data lineage.
        dlg_name (str): DLG identifier for context.

    Returns:
        str: The complete RAG prompt ready for LLM consumption.
    """
    prompt = f"""### SYSTEM ###
You are a Data Lineage Expert AI assistant. You analyze data lineage graphs
to answer questions about data flows, relationships, and dependencies in
enterprise data systems.

You are provided with a context extracted from {dlg_name} in the
{get_domain(dlg_name)} domain. Use ONLY the information in the context
below to answer the question. If the answer cannot be determined from the
context, say so explicitly.

### CONTEXT ###
{context_text}

### QUESTION ###
{question}

### INSTRUCTIONS ###
- Base your answer strictly on the provided context.
- Mention specific node types (Data Table, Data Job, Data Field) and
  relationship types (PARENT_CHILD, DATA_FLOW) when relevant.
- If the question asks about data flow, trace the path from source to target.
- If the question asks about structure, describe parent-child hierarchies.
- Be concise but thorough.

### ANSWER ###
"""
    return prompt


def generate_sample_questions(metadata):
    """
    Generate sample questions tailored to the query node type and
    subgraph structure.

    Args:
        metadata (dict): Subgraph extraction metadata.

    Returns:
        list[str]: Sample questions for the RAG pipeline.
    """
    query_type = metadata["query_type"]
    questions = []

    # Universal questions (work for any node type)
    questions.append("What is the data lineage of this node? "
                     "Describe its upstream sources and downstream targets.")
    questions.append("How many nodes and edges are in this node's neighborhood? "
                     "What types of assets are present?")

    # Type-specific questions
    if query_type == "Data Table":
        questions.append("What fields (columns) belong to this table? "
                         "List them and describe their connections.")
        questions.append("Does this table receive data from any Data Jobs? "
                         "If so, describe the data flow.")
    elif query_type == "Data Job":
        questions.append("What data sources does this job read from? "
                         "What targets does it write to?")
        questions.append("Describe the complete data transformation pipeline "
                         "involving this job.")
    elif query_type == "Data Field":
        questions.append("Which table does this field belong to? "
                         "Is it involved in any data flow transformations?")
        questions.append("Trace the lineage of this field back to its "
                         "original data source.")

    return questions


def try_local_llm_inference(prompt):
    """
    Attempt to run inference using a local LLM via the transformers library.

    This is OPTIONAL. If transformers/torch are not installed, this function
    gracefully returns None and the pipeline continues with prompt-only output.

    Args:
        prompt (str): The complete RAG prompt.

    Returns:
        str or None: The LLM response, or None if local LLM is unavailable.
    """
    try:
        from transformers import pipeline as hf_pipeline
        print("    [LLM] Local transformers library detected.")
        print("    [LLM] Loading text-generation model (this may take time)...")

        # Use a small model suitable for CPU inference
        generator = hf_pipeline(
            "text-generation",
            model="distilgpt2",  # Very small model (~82M params)
            max_new_tokens=256,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )
        result = generator(prompt, max_new_tokens=256)
        generated = result[0]["generated_text"]

        # Extract only the generated answer (after ### ANSWER ###)
        if "### ANSWER ###" in generated:
            answer = generated.split("### ANSWER ###")[-1].strip()
        else:
            answer = generated[len(prompt):].strip()

        return answer if answer else None

    except ImportError:
        # transformers or torch not installed — this is expected and fine
        return None
    except Exception as e:
        print(f"    [LLM] Local inference failed: {e}")
        return None


# ========================================================================
# STEP 4: VISUALIZATION — Subgraph structure
# ========================================================================

def visualize_subgraph(G_sub, metadata, dlg_name, output_dir):
    """
    Visualize the extracted subgraph with node colors by type and
    edge colors by relationship type. The query node is highlighted.

    Args:
        G_sub (nx.DiGraph): The extracted subgraph.
        metadata (dict): Extraction metadata.
        dlg_name (str): DLG identifier.
        output_dir (str): Directory to save the PNG.

    Returns:
        str: Path to the saved image.
    """
    query_node = metadata["query_node"]
    query_type = metadata["query_type"]

    fig, ax = plt.subplots(figsize=(14, 10))
    dark_style(fig, ax)

    # Layout: use spring for small graphs, kamada_kawai for medium
    n = G_sub.number_of_nodes()
    if n < 50:
        pos = nx.spring_layout(G_sub, k=2.0, iterations=100, seed=42)
    elif n < 200:
        pos = nx.spring_layout(G_sub, k=1.5, iterations=50, seed=42)
    else:
        # For larger subgraphs, use a subset of nodes around query
        pos = nx.spring_layout(G_sub, k=1.0, iterations=30, seed=42)

    # Node colors by type
    type_colors = {
        "Data Field": "#4FC3F7",
        "Data Table": "#FF8A65",
        "Data Job": "#81C784",
        "Unknown": "#CE93D8",
    }
    node_colors = []
    node_sizes = []
    for node in G_sub.nodes():
        ntype = G_sub.nodes[node].get("asset_type", "Unknown")
        if node == query_node:
            node_colors.append("#FFD700")  # Gold for query node
            node_sizes.append(300)
        else:
            node_colors.append(type_colors.get(ntype, "#CE93D8"))
            node_sizes.append({"Data Table": 150, "Data Job": 120,
                               "Data Field": 40}.get(ntype, 40))

    # Edge colors by type
    edge_colors = []
    for u, v, edata in G_sub.edges(data=True):
        rtype = edata.get("relation_type", "Unknown")
        if rtype == "DATA_FLOW":
            edge_colors.append("#FF5252")  # Red for data flow
        else:
            edge_colors.append("#616161")  # Gray for parent-child

    # Draw
    nx.draw_networkx_edges(G_sub, pos, ax=ax, edge_color=edge_colors,
                           alpha=0.5, arrows=True, arrowsize=8, width=0.8)
    nx.draw_networkx_nodes(G_sub, pos, ax=ax, node_color=node_colors,
                           node_size=node_sizes, alpha=0.85,
                           edgecolors="white", linewidths=0.5)

    # Legend
    import matplotlib.patches as mpatches
    legend_items = [
        mpatches.Patch(color="#FFD700", label="Query Node"),
        mpatches.Patch(color="#FF8A65", label="Data Table"),
        mpatches.Patch(color="#81C784", label="Data Job"),
        mpatches.Patch(color="#4FC3F7", label="Data Field"),
        mpatches.Patch(color="#FF5252", label="DATA_FLOW edge"),
        mpatches.Patch(color="#616161", label="PARENT_CHILD edge"),
    ]
    ax.legend(handles=legend_items, facecolor="#2D2D2D", edgecolor="white",
              labelcolor="white", fontsize=9, loc="upper left")

    ax.set_title(
        f"{dlg_name} — Subgraph around {query_type} (k={metadata['k_hops']} hops, "
        f"{metadata['subgraph_nodes']} nodes)",
        color="white", fontsize=14, fontweight="bold"
    )
    ax.axis("off")

    plt.tight_layout()
    # Include a short hash of query node in filename to avoid collisions
    short_id = query_node[:8]
    path = os.path.join(output_dir, f"{dlg_name}-rag-subgraph-{short_id}.png")
    plt.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close()
    return path


# ========================================================================
# STEP 5: SUMMARY VISUALIZATION
# ========================================================================

def plot_rag_summary(all_results, output_dir):
    """
    Generate a summary bar chart showing subgraph sizes
    and query node types across all processed DLGs.

    Args:
        all_results (list[dict]): Results from each RAG query.
        output_dir (str): Directory to save the summary PNG.
    """
    if not all_results:
        print("    ⚠ No results to summarize.")
        return

    # Organize data for plotting
    labels = []
    subgraph_nodes = []
    subgraph_edges = []
    query_types = []

    for r in all_results:
        labels.append(f"{r['dlg']}\n{r['query_type'][:5]}")
        subgraph_nodes.append(r['subgraph_nodes'])
        subgraph_edges.append(r['subgraph_edges'])
        query_types.append(r['query_type'])

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(16, 7))
    dark_style(fig, ax)

    bars1 = ax.bar(x - width/2, subgraph_nodes, width,
                   color="#42A5F5", label="Subgraph Nodes", edgecolor="white", linewidth=0.3)
    bars2 = ax.bar(x + width/2, subgraph_edges, width,
                   color="#66BB6A", label="Subgraph Edges", edgecolor="white", linewidth=0.3)

    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                str(int(height)), ha='center', va='bottom', color='white', fontsize=8)
    for bar in bars2:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                str(int(height)), ha='center', va='bottom', color='white', fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, color="white", fontsize=8, rotation=45, ha="right")
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("Phase 3 — Graph RAG: Extracted Subgraph Sizes per Query",
                 color="white", fontsize=16, fontweight="bold")
    ax.legend(facecolor="#2D2D2D", edgecolor="white", labelcolor="white", fontsize=11)

    plt.tight_layout()
    path = os.path.join(output_dir, "phase3_rag_summary.png")
    plt.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close()
    print(f"    Saved: {path}")


# ========================================================================
# MAIN — Run the full Phase 3 pipeline
# ========================================================================

def main():
    """
    Main entry point for Phase 3 — Graph RAG.

    Pipeline:
      1. Check data existence
      2. For each Small-scale DLG:
         a. Load and build the graph
         b. Select interesting query nodes automatically
         c. Extract k-hop subgraph around each query node
         d. Transform subgraph to natural language text
         e. Build RAG prompt with sample questions
         f. (Optional) Run local LLM inference
         g. Save prompts to .txt files
         h. Visualize the extracted subgraph
      3. Generate summary chart
    """
    print("=" * 80)
    print("  PHASE 3 — GRAPH RAG (Retrieval-Augmented Generation)")
    print("=" * 80)

    # --- Create output directories ---
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(PROMPTS_DIR, exist_ok=True)
    print(f"\n  Output directory: {OUTPUT_DIR}")
    print(f"  Prompts directory: {PROMPTS_DIR}")

    # --- Step 0: Verify data exists ---
    data_ok = check_data_exists(BASE_DIR)
    if not data_ok:
        print("\n  ✗ ABORTING: Required data files are missing.")
        print("    Please ensure Node/ and Edge/ folders contain all DLG JSON files.")
        sys.exit(1)

    # --- Process each small DLG ---
    target_dlgs = SMALL_DLGS
    print(f"\n  Target DLGs: {target_dlgs}")
    print(f"  (Small scale only for tractable extraction)\n")

    all_results = []       # Collect results for summary
    total_prompts = 0      # Count total prompts generated

    for dlg_name in target_dlgs:
        print(f"\n{'─' * 60}")
        print(f"  {dlg_name} ({SCALE[dlg_name]}) — {get_domain(dlg_name)}")
        print(f"{'─' * 60}")

        # --- Load graph ---
        G = load_and_build(BASE_DIR, dlg_name)
        if G is None:
            print(f"    ✗ Skipping {dlg_name}: could not load graph.")
            continue
        print(f"    ✓ Graph loaded: {G.number_of_nodes()} nodes, "
              f"{G.number_of_edges()} edges")

        # --- Select query nodes ---
        queries = select_query_nodes(G, dlg_name, num_queries=3)
        if not queries:
            print(f"    ⚠ No suitable query nodes found in {dlg_name}. Skipping.")
            continue
        print(f"    ✓ Selected {len(queries)} query nodes:")
        for q in queries:
            print(f"      - {q['asset_type']}: {q['node_id'][:16]}... "
                  f"({q['reason']})")

        # --- Process each query ---
        for qi, query in enumerate(queries):
            print(f"\n    --- Query {qi+1}/{len(queries)}: "
                  f"{query['asset_type']} ---")

            # Step 1: Subgraph extraction
            G_sub, metadata = extract_khop_subgraph(
                G, query["node_id"], k=K_HOPS, max_nodes=MAX_SUBGRAPH_NODES
            )
            if G_sub is None:
                print(f"      ✗ Extraction failed: {metadata.get('error', 'Unknown')}")
                continue
            print(f"      ✓ Subgraph extracted: {metadata['subgraph_nodes']} nodes, "
                  f"{metadata['subgraph_edges']} edges")

            # Step 2: Textual transformation
            context_text = subgraph_to_text(G_sub, metadata, dlg_name)
            print(f"      ✓ Text context generated: {len(context_text)} characters")

            # Step 3: Generate sample questions & build RAG prompts
            questions = generate_sample_questions(metadata)
            print(f"      ✓ Generated {len(questions)} sample questions")

            for qj, question in enumerate(questions):
                prompt = build_rag_prompt(context_text, question, dlg_name)

                # Try local LLM (optional — will gracefully skip if not available)
                llm_response = try_local_llm_inference(prompt)

                # Save prompt (and response if available) to file
                short_id = query["node_id"][:8]
                prompt_filename = f"{dlg_name}-query{qi+1}-q{qj+1}-{short_id}.txt"
                prompt_path = os.path.join(PROMPTS_DIR, prompt_filename)

                with open(prompt_path, 'w', encoding='utf-8') as f:
                    f.write(prompt)
                    if llm_response:
                        f.write(f"\n\n### LLM RESPONSE ###\n{llm_response}\n")

                total_prompts += 1

            # Step 4: Visualize subgraph (for the first query only to save time)
            if qi == 0:
                img_path = visualize_subgraph(G_sub, metadata, dlg_name, OUTPUT_DIR)
                print(f"      ✓ Subgraph visualization saved: {img_path}")

            # Collect results for summary
            all_results.append({
                "dlg": dlg_name,
                "query_node": query["node_id"][:16],
                "query_type": query["asset_type"],
                "reason": query["reason"],
                "subgraph_nodes": metadata["subgraph_nodes"],
                "subgraph_edges": metadata["subgraph_edges"],
                "context_length": len(context_text),
                "questions": len(questions),
            })

    # --- Step 5: Summary visualization ---
    print(f"\n{'─' * 60}")
    print("  Generating summary visualization...")
    plot_rag_summary(all_results, OUTPUT_DIR)

    # --- Final Report ---
    print(f"\n{'=' * 80}")
    print("  PHASE 3 RESULTS SUMMARY")
    print(f"{'=' * 80}")
    print(f"  {'DLG':<8} {'Query Type':<14} {'Subgraph':>10} {'Context':>10} {'Questions':>10}")
    print(f"  {'':8} {'':14} {'Nodes':>10} {'Chars':>10} {'':>10}")
    print("  " + "-" * 60)

    for r in all_results:
        print(f"  {r['dlg']:<8} {r['query_type']:<14} "
              f"{r['subgraph_nodes']:>10} {r['context_length']:>10} "
              f"{r['questions']:>10}")

    print(f"\n  Total RAG prompts generated: {total_prompts}")
    print(f"  Prompts saved to: {PROMPTS_DIR}")

    # Check if local LLM was available
    try:
        import transformers
        llm_status = "✓ Local LLM (transformers) available"
    except ImportError:
        llm_status = ("⚠ Local LLM not available (transformers not installed). "
                      "Prompts saved for external LLM use.")
    print(f"  {llm_status}")

    print(f"\n{'=' * 80}")
    print("  PHASE 3 STATUS: COMPLETE")
    print(f"{'=' * 80}")
    print("  Done: Subgraph extraction (k-hop neighborhood)")
    print("  Done: Textual transformation (structured NL context)")
    print("  Done: RAG prompt generation (LLM-ready)")
    print("  Done: Subgraph visualizations")
    print()
    print("  NEXT: Phase 4 – Fine-tuning")
    print("    -> Synthetic QA generation from lineage data")
    print("    -> LLM fine-tuning on domain-specific data")
    print("    -> Evaluation & comparison")
    print(f"{'=' * 80}")


if __name__ == "__main__":
    main()
