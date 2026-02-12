import json
import os
import glob
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ============================================================
# PHASE 1 – GRAPH MODELING
# Step 1: Parsing JSON  ✅
# Step 2: Graph Construction  ✅
# Step 3: Metrics Analysis  ✅
# ============================================================

# --- Domain mapping ---
DOMAINS = {
    "Cloud Infrastructure": ["DLG1", "DLG2", "DLG3", "DLG4", "DLG5", "DLG6"],
    "Customer Service":     ["DLG7", "DLG8", "DLG9", "DLG10", "DLG11", "DLG12"],
    "Operation Analysis":   ["DLG13", "DLG14", "DLG15", "DLG16", "DLG17", "DLG18"],
}

SCALE = {
    "DLG1": "Small", "DLG2": "Small", "DLG3": "Small", "DLG4": "Small",
    "DLG5": "Medium", "DLG6": "Large",
    "DLG7": "Small", "DLG8": "Small", "DLG9": "Small",
    "DLG10": "Medium", "DLG11": "Medium", "DLG12": "Medium",
    "DLG13": "Medium", "DLG14": "Small", "DLG15": "Small",
    "DLG16": "Medium", "DLG17": "Small", "DLG18": "Large",
}


# ---- Step 1: Parsing JSON ----

def load_single_dlg(base_dir, dlg_name):
    """Charge les nodes et edges d'un seul fichier DLG."""
    node_path = os.path.join(base_dir, "Node", f"{dlg_name}-node.json")
    edge_path = os.path.join(base_dir, "Edge", f"{dlg_name}-edge.json")
    with open(node_path, 'r', encoding='utf-8') as f:
        nodes = json.load(f).get("nodes", [])
    with open(edge_path, 'r', encoding='utf-8') as f:
        edges = json.load(f).get("edges", [])
    return nodes, edges


# ---- Step 2: Graph Construction ----

def build_graph(nodes, edges):
    """Construit un graphe dirigé NetworkX."""
    G = nx.DiGraph()
    for node in nodes:
        G.add_node(node["asset_id"], asset_type=node["asset_type"])
    for edge in edges:
        G.add_edge(
            edge["source"], edge["target"],
            relation_id=edge["relation_id"],
            relation_type=edge["relation_type"]
        )
    return G


# ---- Step 3: Metrics Analysis ----

def compute_metrics(G, dlg_name):
    """Calcule les métriques clés d'un graphe."""
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()

    # Node type distribution
    type_counts = {}
    for n in G.nodes():
        t = G.nodes[n].get("asset_type", "Unknown")
        type_counts[t] = type_counts.get(t, 0) + 1

    # Edge type distribution
    rel_counts = {}
    for u, v in G.edges():
        t = G.edges[u, v].get("relation_type", "Unknown")
        rel_counts[t] = rel_counts.get(t, 0) + 1

    # Degree statistics
    in_degrees = [d for _, d in G.in_degree()]
    out_degrees = [d for _, d in G.out_degree()]
    avg_in = sum(in_degrees) / max(len(in_degrees), 1)
    avg_out = sum(out_degrees) / max(len(out_degrees), 1)
    max_in = max(in_degrees) if in_degrees else 0
    max_out = max(out_degrees) if out_degrees else 0

    # Connected components (weakly for DiGraph)
    n_components = nx.number_weakly_connected_components(G)
    largest_cc = max(nx.weakly_connected_components(G), key=len)
    largest_cc_size = len(largest_cc)

    # Density
    density = nx.density(G)

    # DAG check
    is_dag = nx.is_directed_acyclic_graph(G)

    metrics = {
        "dlg": dlg_name,
        "scale": SCALE.get(dlg_name, "?"),
        "nodes": n_nodes,
        "edges": n_edges,
        "node_types": type_counts,
        "edge_types": rel_counts,
        "avg_in_degree": round(avg_in, 2),
        "avg_out_degree": round(avg_out, 2),
        "max_in_degree": max_in,
        "max_out_degree": max_out,
        "density": round(density, 6),
        "weakly_connected_components": n_components,
        "largest_component_size": largest_cc_size,
        "is_dag": is_dag,
    }
    return metrics


def print_metrics_table(all_metrics, domain_name):
    """Affiche un tableau de métriques pour un domaine."""
    print(f"\n{'='*80}")
    print(f"  {domain_name}")
    print(f"{'='*80}")
    header = f"{'DLG':<7} {'Scale':<8} {'Nodes':>7} {'Edges':>7} {'Density':>10} {'AvgIn':>7} {'AvgOut':>7} {'MaxIn':>6} {'MaxOut':>7} {'WCC':>5} {'DAG':>5}"
    print(header)
    print("-" * len(header))
    for m in all_metrics:
        print(f"{m['dlg']:<7} {m['scale']:<8} {m['nodes']:>7} {m['edges']:>7} {m['density']:>10.6f} "
              f"{m['avg_in_degree']:>7.2f} {m['avg_out_degree']:>7.2f} {m['max_in_degree']:>6} {m['max_out_degree']:>7} "
              f"{m['weakly_connected_components']:>5} {'Yes' if m['is_dag'] else 'No':>5}")


# ---- Visualization (Small graphs only) ----

def visualize_graph(G, title, output_path):
    """Visualise un graphe de taille raisonnable."""
    node_type_colors = {
        "Data Field": "#4FC3F7",
        "Data Table": "#FF8A65",
        "Data Job": "#81C784",
    }
    edge_type_colors = {
        "PARENT_CHILD": "#888888",
        "DATA_FLOW": "#E53935",
    }

    node_colors = [node_type_colors.get(G.nodes[n].get("asset_type", ""), "#CE93D8") for n in G.nodes()]
    node_sizes = []
    for n in G.nodes():
        atype = G.nodes[n].get("asset_type", "")
        if atype == "Data Table":
            node_sizes.append(200)
        elif atype == "Data Job":
            node_sizes.append(150)
        else:
            node_sizes.append(40)

    edge_colors = [edge_type_colors.get(G.edges[u, v].get("relation_type", ""), "#BDBDBD") for u, v in G.edges()]

    pos = nx.spring_layout(G, k=0.8, iterations=50, seed=42)

    fig, ax = plt.subplots(1, 1, figsize=(20, 14))
    fig.patch.set_facecolor("#1E1E1E")
    ax.set_facecolor("#1E1E1E")

    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=edge_colors, alpha=0.4, width=0.5,
                           arrows=True, arrowsize=8)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors, node_size=node_sizes,
                           alpha=0.85, edgecolors="white", linewidths=0.3)

    legend_handles = [mpatches.Patch(color=c, label=l) for l, c in node_type_colors.items()]
    legend_handles += [mpatches.Patch(color=c, label=f"Edge: {l}") for l, c in edge_type_colors.items()]

    ax.legend(handles=legend_handles, loc="upper left", fontsize=10,
              facecolor="#2D2D2D", edgecolor="white", labelcolor="white")
    ax.set_title(title, color="white", fontsize=16, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


# ---- Main ----

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(base_dir, "graphs")
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 80)
    print("  PHASE 1 – GRAPH MODELING")
    print("=" * 80)

    # Step 1 & 2: Load + Build all graphs
    all_graphs = {}
    all_metrics_by_domain = {}

    for domain, dlg_list in DOMAINS.items():
        domain_metrics = []
        for dlg_name in dlg_list:
            print(f"  Loading {dlg_name}...", end=" ")
            nodes, edges = load_single_dlg(base_dir, dlg_name)
            G = build_graph(nodes, edges)
            all_graphs[dlg_name] = G
            print(f"{G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

            # Step 3: Metrics
            metrics = compute_metrics(G, dlg_name)
            domain_metrics.append(metrics)

        all_metrics_by_domain[domain] = domain_metrics

    # Print metrics tables per domain
    print("\n" + "=" * 80)
    print("  STEP 3: METRICS ANALYSIS")
    print("=" * 80)
    for domain, metrics_list in all_metrics_by_domain.items():
        print_metrics_table(metrics_list, domain)

    # Node type breakdown per domain
    print(f"\n{'='*80}")
    print("  NODE TYPE DISTRIBUTION PER DOMAIN")
    print(f"{'='*80}")
    for domain, metrics_list in all_metrics_by_domain.items():
        total_types = {}
        for m in metrics_list:
            for t, c in m["node_types"].items():
                total_types[t] = total_types.get(t, 0) + c
        total = sum(total_types.values())
        print(f"\n  {domain} (total: {total} nodes)")
        for t, c in sorted(total_types.items()):
            print(f"    {t:<15} {c:>7}  ({100*c/total:.1f}%)")

    # Edge type breakdown per domain
    print(f"\n{'='*80}")
    print("  EDGE TYPE DISTRIBUTION PER DOMAIN")
    print(f"{'='*80}")
    for domain, metrics_list in all_metrics_by_domain.items():
        total_types = {}
        for m in metrics_list:
            for t, c in m["edge_types"].items():
                total_types[t] = total_types.get(t, 0) + c
        total = sum(total_types.values())
        print(f"\n  {domain} (total: {total} edges)")
        for t, c in sorted(total_types.items()):
            print(f"    {t:<15} {c:>7}  ({100*c/total:.1f}%)")

    # Visualize only small scale graphs
    print(f"\n{'='*80}")
    print("  VISUALIZATION (Small scale DLGs only)")
    print(f"{'='*80}")

    for dlg_name, G in all_graphs.items():
        if SCALE.get(dlg_name) == "Small":
            title = f"{dlg_name} — {G.number_of_nodes()} nodes, {G.number_of_edges()} edges"
            output_path = os.path.join(output_dir, f"{dlg_name}-graph.png")
            print(f"  Generating {dlg_name}-graph.png...")
            visualize_graph(G, title, output_path)

    print(f"\n  Graphs saved to: {output_dir}")

    # Summary
    print(f"\n{'='*80}")
    print("  PHASE 1 STATUS: COMPLETE ✓")
    print(f"{'='*80}")
    print("  ✓ Step 1: Parsing JSON — 18 DLG files loaded")
    print("  ✓ Step 2: Graph Construction — 18 DiGraphs built")
    print("  ✓ Step 3: Metrics Analysis — computed for all 18 DLGs")
    print("  ✓ Visualization — small-scale DLGs rendered")
    print()
    print("  NEXT: Phase 2 – Graph Intelligence")
    print("    → Node embeddings (GraphSAGE / Node2Vec)")
    print("    → Relation prediction")
    print(f"{'='*80}")

    return all_graphs


if __name__ == "__main__":
    graphs = main()