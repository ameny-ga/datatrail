"""
Generate metrics visualization charts for DLG-DG-23 dataset.
Outputs PNG files in the graphs/ folder.
"""
import json
import os
import glob
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# --- Domain & Scale Config ---
DOMAINS = {
    "Cloud Infrastructure": ["DLG1", "DLG2", "DLG3", "DLG4", "DLG5", "DLG6"],
    "Customer Service":     ["DLG7", "DLG8", "DLG9", "DLG10", "DLG11", "DLG12"],
    "Operation Analysis":   ["DLG13", "DLG14", "DLG15", "DLG16", "DLG17", "DLG18"],
}
DOMAIN_COLORS = {
    "Cloud Infrastructure": "#42A5F5",
    "Customer Service":     "#66BB6A",
    "Operation Analysis":   "#FFA726",
}
SCALE = {
    "DLG1": "Small", "DLG2": "Small", "DLG3": "Small", "DLG4": "Small",
    "DLG5": "Medium", "DLG6": "Large",
    "DLG7": "Small", "DLG8": "Small", "DLG9": "Small",
    "DLG10": "Medium", "DLG11": "Medium", "DLG12": "Medium",
    "DLG13": "Medium", "DLG14": "Small", "DLG15": "Small",
    "DLG16": "Medium", "DLG17": "Small", "DLG18": "Large",
}
ALL_DLG_ORDER = [f"DLG{i}" for i in range(1, 19)]


def load_and_build(base_dir, dlg_name):
    with open(os.path.join(base_dir, "Node", f"{dlg_name}-node.json"), 'r', encoding='utf-8') as f:
        nodes = json.load(f).get("nodes", [])
    with open(os.path.join(base_dir, "Edge", f"{dlg_name}-edge.json"), 'r', encoding='utf-8') as f:
        edges = json.load(f).get("edges", [])
    G = nx.DiGraph()
    for n in nodes:
        G.add_node(n["asset_id"], asset_type=n["asset_type"])
    for e in edges:
        G.add_edge(e["source"], e["target"], relation_type=e["relation_type"])
    return G


def get_domain(dlg):
    for d, lst in DOMAINS.items():
        if dlg in lst:
            return d
    return "Unknown"


def dark_style(fig, ax):
    fig.patch.set_facecolor("#1E1E1E")
    ax.set_facecolor("#1E1E1E")
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.title.set_color("white")
    for spine in ax.spines.values():
        spine.set_color("#555555")


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(base_dir, "graphs")
    os.makedirs(out_dir, exist_ok=True)

    # Load all graphs and compute metrics
    print("Loading all DLGs...")
    metrics = {}
    graphs = {}
    for dlg in ALL_DLG_ORDER:
        G = load_and_build(base_dir, dlg)
        graphs[dlg] = G
        in_deg = [d for _, d in G.in_degree()]
        out_deg = [d for _, d in G.out_degree()]
        type_counts = {}
        for n in G.nodes():
            t = G.nodes[n].get("asset_type", "Unknown")
            type_counts[t] = type_counts.get(t, 0) + 1
        rel_counts = {}
        for u, v in G.edges():
            t = G.edges[u, v].get("relation_type", "Unknown")
            rel_counts[t] = rel_counts.get(t, 0) + 1
        metrics[dlg] = {
            "nodes": G.number_of_nodes(),
            "edges": G.number_of_edges(),
            "density": nx.density(G),
            "avg_in": sum(in_deg) / max(len(in_deg), 1),
            "avg_out": sum(out_deg) / max(len(out_deg), 1),
            "max_in": max(in_deg) if in_deg else 0,
            "max_out": max(out_deg) if out_deg else 0,
            "is_dag": nx.is_directed_acyclic_graph(G),
            "wcc": nx.number_weakly_connected_components(G),
            "node_types": type_counts,
            "edge_types": rel_counts,
        }
        print(f"  {dlg}: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    # ============================================
    # Chart 1: Nodes & Edges per DLG
    # ============================================
    print("\nGenerating metrics_nodes_edges.png...")
    fig, ax = plt.subplots(figsize=(16, 7))
    dark_style(fig, ax)
    x = np.arange(len(ALL_DLG_ORDER))
    w = 0.35
    nodes_vals = [metrics[d]["nodes"] for d in ALL_DLG_ORDER]
    edges_vals = [metrics[d]["edges"] for d in ALL_DLG_ORDER]
    bar_colors_n = [DOMAIN_COLORS[get_domain(d)] for d in ALL_DLG_ORDER]
    bar_colors_e = [plt.matplotlib.colors.to_rgba(DOMAIN_COLORS[get_domain(d)], 0.6) for d in ALL_DLG_ORDER]

    bars1 = ax.bar(x - w/2, nodes_vals, w, color=bar_colors_n, label="Nodes", edgecolor="white", linewidth=0.5)
    bars2 = ax.bar(x + w/2, edges_vals, w, color=bar_colors_e, label="Edges", edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(ALL_DLG_ORDER, rotation=45, ha="right", color="white")
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("Nodes & Edges per DLG", fontsize=16, fontweight="bold")
    ax.legend(facecolor="#2D2D2D", edgecolor="white", labelcolor="white", fontsize=11)
    ax.set_yscale("log")
    ax.set_ylabel("Count (log scale)", fontsize=12)

    # Domain separators
    ax.axvline(x=5.5, color="white", linestyle="--", alpha=0.3)
    ax.axvline(x=11.5, color="white", linestyle="--", alpha=0.3)
    ax.text(2.5, max(nodes_vals)*1.3, "Cloud Infrastructure", ha="center", color="#42A5F5", fontsize=10, fontweight="bold")
    ax.text(8.5, max(nodes_vals)*1.3, "Customer Service", ha="center", color="#66BB6A", fontsize=10, fontweight="bold")
    ax.text(14.5, max(nodes_vals)*1.3, "Operation Analysis", ha="center", color="#FFA726", fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "metrics_nodes_edges.png"), dpi=150, facecolor=fig.get_facecolor())
    plt.close()

    # ============================================
    # Chart 2: Density per DLG
    # ============================================
    print("Generating metrics_density.png...")
    fig, ax = plt.subplots(figsize=(16, 6))
    dark_style(fig, ax)
    density_vals = [metrics[d]["density"] for d in ALL_DLG_ORDER]
    colors = [DOMAIN_COLORS[get_domain(d)] for d in ALL_DLG_ORDER]
    ax.bar(x, density_vals, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(ALL_DLG_ORDER, rotation=45, ha="right", color="white")
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("Graph Density per DLG (lower = sparser)", fontsize=16, fontweight="bold")
    ax.axvline(x=5.5, color="white", linestyle="--", alpha=0.3)
    ax.axvline(x=11.5, color="white", linestyle="--", alpha=0.3)

    # Annotate values
    for i, v in enumerate(density_vals):
        ax.text(i, v + max(density_vals)*0.02, f"{v:.4f}", ha="center", va="bottom", color="white", fontsize=7, rotation=45)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "metrics_density.png"), dpi=150, facecolor=fig.get_facecolor())
    plt.close()

    # ============================================
    # Chart 3: Max In/Out Degree
    # ============================================
    print("Generating metrics_degree.png...")
    fig, ax = plt.subplots(figsize=(16, 7))
    dark_style(fig, ax)
    max_in = [metrics[d]["max_in"] for d in ALL_DLG_ORDER]
    max_out = [metrics[d]["max_out"] for d in ALL_DLG_ORDER]

    ax.bar(x - w/2, max_in, w, color="#EF5350", label="Max In-Degree", edgecolor="white", linewidth=0.5)
    ax.bar(x + w/2, max_out, w, color="#AB47BC", label="Max Out-Degree", edgecolor="white", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(ALL_DLG_ORDER, rotation=45, ha="right", color="white")
    ax.set_ylabel("Degree", fontsize=12)
    ax.set_title("Max In-Degree vs Max Out-Degree per DLG", fontsize=16, fontweight="bold")
    ax.legend(facecolor="#2D2D2D", edgecolor="white", labelcolor="white", fontsize=11)
    ax.axvline(x=5.5, color="white", linestyle="--", alpha=0.3)
    ax.axvline(x=11.5, color="white", linestyle="--", alpha=0.3)

    # Annotate max out values
    for i, v in enumerate(max_out):
        ax.text(i + w/2, v + 3, str(v), ha="center", va="bottom", color="#CE93D8", fontsize=7)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "metrics_degree.png"), dpi=150, facecolor=fig.get_facecolor())
    plt.close()

    # ============================================
    # Chart 4: Node Type Distribution per Domain
    # ============================================
    print("Generating metrics_node_types.png...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.patch.set_facecolor("#1E1E1E")

    type_colors = {"Data Field": "#4FC3F7", "Data Table": "#FF8A65", "Data Job": "#81C784"}

    for idx, (domain, dlg_list) in enumerate(DOMAINS.items()):
        ax = axes[idx]
        ax.set_facecolor("#1E1E1E")
        totals = {"Data Field": 0, "Data Table": 0, "Data Job": 0}
        for dlg in dlg_list:
            for t, c in metrics[dlg]["node_types"].items():
                totals[t] = totals.get(t, 0) + c

        labels = list(totals.keys())
        sizes = list(totals.values())
        colors_pie = [type_colors[l] for l in labels]
        wedges, texts, autotexts = ax.pie(
            sizes, labels=labels, autopct="%1.1f%%",
            colors=colors_pie, textprops={"color": "white", "fontsize": 10},
            pctdistance=0.75, startangle=90
        )
        for t in autotexts:
            t.set_fontsize(9)
            t.set_color("white")
        ax.set_title(domain, color="white", fontsize=13, fontweight="bold")

    fig.suptitle("Node Type Distribution per Domain", color="white", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "metrics_node_types.png"), dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close()

    # ============================================
    # Chart 5: Edge Type Distribution per Domain
    # ============================================
    print("Generating metrics_edge_types.png...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.patch.set_facecolor("#1E1E1E")

    edge_colors_map = {"PARENT_CHILD": "#888888", "DATA_FLOW": "#E53935"}

    for idx, (domain, dlg_list) in enumerate(DOMAINS.items()):
        ax = axes[idx]
        ax.set_facecolor("#1E1E1E")
        totals = {"PARENT_CHILD": 0, "DATA_FLOW": 0}
        for dlg in dlg_list:
            for t, c in metrics[dlg]["edge_types"].items():
                totals[t] = totals.get(t, 0) + c

        labels = list(totals.keys())
        sizes = list(totals.values())
        colors_pie = [edge_colors_map[l] for l in labels]
        wedges, texts, autotexts = ax.pie(
            sizes, labels=labels, autopct="%1.1f%%",
            colors=colors_pie, textprops={"color": "white", "fontsize": 10},
            pctdistance=0.75, startangle=90
        )
        for t in autotexts:
            t.set_fontsize(9)
            t.set_color("white")
        ax.set_title(domain, color="white", fontsize=13, fontweight="bold")

    fig.suptitle("Edge Type Distribution per Domain", color="white", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "metrics_edge_types.png"), dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close()

    # ============================================
    # Chart 6: DAG Status + Scale Overview
    # ============================================
    print("Generating metrics_dag_status.png...")
    fig, ax = plt.subplots(figsize=(16, 5))
    dark_style(fig, ax)

    scale_colors = {"Small": "#4FC3F7", "Medium": "#FFA726", "Large": "#EF5350"}
    bar_c = [scale_colors[SCALE[d]] for d in ALL_DLG_ORDER]
    bar_vals = [metrics[d]["nodes"] for d in ALL_DLG_ORDER]

    bars = ax.bar(x, bar_vals, color=bar_c, edgecolor="white", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(ALL_DLG_ORDER, rotation=45, ha="right", color="white")
    ax.set_ylabel("Nodes (log scale)", fontsize=12)
    ax.set_yscale("log")
    ax.set_title("DLG Scale & DAG Status", fontsize=16, fontweight="bold")

    # Mark non-DAGs
    for i, dlg in enumerate(ALL_DLG_ORDER):
        if not metrics[dlg]["is_dag"]:
            ax.text(i, bar_vals[i] * 1.3, "CYCLE", ha="center", va="bottom",
                    color="#FF1744", fontsize=9, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="#FF1744", alpha=0.2, edgecolor="#FF1744"))

    # Scale legend
    from matplotlib.patches import Patch
    legend_h = [Patch(color=c, label=l) for l, c in scale_colors.items()]
    legend_h.append(Patch(color="#FF1744", alpha=0.3, label="Has Cycle (not DAG)"))
    ax.legend(handles=legend_h, facecolor="#2D2D2D", edgecolor="white", labelcolor="white", fontsize=10)

    ax.axvline(x=5.5, color="white", linestyle="--", alpha=0.3)
    ax.axvline(x=11.5, color="white", linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "metrics_dag_status.png"), dpi=150, facecolor=fig.get_facecolor())
    plt.close()

    # ============================================
    # Chart 7: Stacked node types per DLG
    # ============================================
    print("Generating metrics_node_types_per_dlg.png...")
    fig, ax = plt.subplots(figsize=(16, 7))
    dark_style(fig, ax)

    fields = [metrics[d]["node_types"].get("Data Field", 0) for d in ALL_DLG_ORDER]
    tables = [metrics[d]["node_types"].get("Data Table", 0) for d in ALL_DLG_ORDER]
    jobs = [metrics[d]["node_types"].get("Data Job", 0) for d in ALL_DLG_ORDER]

    ax.bar(x, fields, label="Data Field", color="#4FC3F7", edgecolor="white", linewidth=0.3)
    ax.bar(x, tables, bottom=fields, label="Data Table", color="#FF8A65", edgecolor="white", linewidth=0.3)
    ax.bar(x, jobs, bottom=[f+t for f, t in zip(fields, tables)], label="Data Job", color="#81C784", edgecolor="white", linewidth=0.3)

    ax.set_xticks(x)
    ax.set_xticklabels(ALL_DLG_ORDER, rotation=45, ha="right", color="white")
    ax.set_ylabel("Count (log scale)", fontsize=12)
    ax.set_yscale("log")
    ax.set_title("Node Type Breakdown per DLG", fontsize=16, fontweight="bold")
    ax.legend(facecolor="#2D2D2D", edgecolor="white", labelcolor="white", fontsize=11)
    ax.axvline(x=5.5, color="white", linestyle="--", alpha=0.3)
    ax.axvline(x=11.5, color="white", linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "metrics_node_types_per_dlg.png"), dpi=150, facecolor=fig.get_facecolor())
    plt.close()

    print(f"\nAll charts saved to: {out_dir}")
    print("Files generated:")
    for f in sorted(os.listdir(out_dir)):
        if f.startswith("metrics_"):
            print(f"  {f}")


if __name__ == "__main__":
    main()
