"""
PHASE 2 – Graph Intelligence
- Node embeddings (Node2Vec)
- Embedding visualization (t-SNE)
- Relation prediction (link prediction)
"""
import json
import os
import glob
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.manifold import TSNE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix, roc_curve
)
from node2vec import Node2Vec


# --- Config ---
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

# Node2Vec parameters
EMBEDDING_DIM = 64
WALK_LENGTH = 30
NUM_WALKS = 50
P = 1       # return parameter
Q = 0.5     # in-out parameter (<1 favors DFS-like, explores further)
WORKERS = 1
WINDOW = 10
MIN_COUNT = 1
EPOCHS = 10

# Only process small DLGs for embeddings (fast enough)
SMALL_DLGS = [d for d, s in SCALE.items() if s == "Small"]


def load_and_build(base_dir, dlg_name):
    """Load a DLG and build a NetworkX DiGraph."""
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


# ============================================================
# STEP 1: Node Embeddings (Node2Vec)
# ============================================================

def compute_embeddings(G, dlg_name):
    """Compute Node2Vec embeddings for a graph."""
    print(f"  [{dlg_name}] Computing Node2Vec embeddings...")
    print(f"    params: dim={EMBEDDING_DIM}, walks={NUM_WALKS}, length={WALK_LENGTH}, p={P}, q={Q}")

    # Node2Vec requires undirected or can work on directed
    node2vec = Node2Vec(
        G, dimensions=EMBEDDING_DIM,
        walk_length=WALK_LENGTH, num_walks=NUM_WALKS,
        p=P, q=Q, workers=WORKERS, quiet=True
    )
    model = node2vec.fit(window=WINDOW, min_count=MIN_COUNT, epochs=EPOCHS)

    # Extract embeddings
    node_ids = list(G.nodes())
    embeddings = {}
    for node_id in node_ids:
        if str(node_id) in model.wv:
            embeddings[node_id] = model.wv[str(node_id)]

    print(f"    Embedded {len(embeddings)}/{len(node_ids)} nodes")
    return embeddings, model


# ============================================================
# STEP 2: Embedding Visualization (t-SNE)
# ============================================================

def visualize_embeddings(G, embeddings, dlg_name, output_dir):
    """Visualize embeddings using t-SNE, colored by node type."""
    print(f"  [{dlg_name}] t-SNE visualization...")

    node_ids = [n for n in embeddings.keys()]
    vectors = np.array([embeddings[n] for n in node_ids])
    types = [G.nodes[n].get("asset_type", "Unknown") for n in node_ids]

    # t-SNE reduction to 2D
    perplexity = min(30, len(node_ids) - 1)
    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity, max_iter=1000)
    coords = tsne.fit_transform(vectors)

    # Plot
    type_colors = {"Data Field": "#4FC3F7", "Data Table": "#FF8A65", "Data Job": "#81C784"}
    type_sizes = {"Data Field": 15, "Data Table": 80, "Data Job": 60}

    fig, ax = plt.subplots(figsize=(14, 10))
    dark_style(fig, ax)

    for t in ["Data Field", "Data Table", "Data Job"]:
        mask = [i for i, tp in enumerate(types) if tp == t]
        if mask:
            ax.scatter(
                coords[mask, 0], coords[mask, 1],
                c=type_colors.get(t, "#CE93D8"),
                s=type_sizes.get(t, 20),
                alpha=0.7, label=t, edgecolors="white", linewidths=0.3
            )

    ax.legend(facecolor="#2D2D2D", edgecolor="white", labelcolor="white", fontsize=11)
    ax.set_title(f"{dlg_name} — Node2Vec Embeddings (t-SNE)", color="white", fontsize=16, fontweight="bold")
    ax.set_xlabel("t-SNE dim 1", fontsize=11)
    ax.set_ylabel("t-SNE dim 2", fontsize=11)
    ax.axis("off")

    plt.tight_layout()
    path = os.path.join(output_dir, f"{dlg_name}-embeddings.png")
    plt.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close()
    print(f"    Saved: {path}")


# ============================================================
# STEP 3: Relation Prediction (Link Prediction)
# ============================================================

def generate_negative_edges(G, num_neg):
    """Generate negative edges (non-existing) for training."""
    neg_edges = []
    nodes = list(G.nodes())
    rng = np.random.RandomState(42)
    attempts = 0
    max_attempts = num_neg * 20
    while len(neg_edges) < num_neg and attempts < max_attempts:
        u = nodes[rng.randint(len(nodes))]
        v = nodes[rng.randint(len(nodes))]
        if u != v and not G.has_edge(u, v) and not G.has_edge(v, u):
            neg_edges.append((u, v))
        attempts += 1
    return neg_edges


def edge_features(G, embeddings, u, v):
    """Compute rich edge features: multiple embedding operators + structural features."""
    if u not in embeddings or v not in embeddings:
        return None
    eu, ev = embeddings[u], embeddings[v]

    # Embedding-based operators
    hadamard = eu * ev
    l1 = np.abs(eu - ev)
    l2 = (eu - ev) ** 2
    avg = (eu + ev) / 2
    cosine_sim = np.dot(eu, ev) / (np.linalg.norm(eu) * np.linalg.norm(ev) + 1e-8)

    # Structural features
    deg_u_in = G.in_degree(u)
    deg_u_out = G.out_degree(u)
    deg_v_in = G.in_degree(v)
    deg_v_out = G.out_degree(v)
    common_neighbors = len(set(G.predecessors(u)) & set(G.predecessors(v))) + \
                       len(set(G.successors(u)) & set(G.successors(v)))
    # Jaccard-like
    neighbors_u = set(G.predecessors(u)) | set(G.successors(u))
    neighbors_v = set(G.predecessors(v)) | set(G.successors(v))
    union = len(neighbors_u | neighbors_v)
    jaccard = len(neighbors_u & neighbors_v) / max(union, 1)
    # Type encoding
    type_u = G.nodes[u].get("asset_type", "")
    type_v = G.nodes[v].get("asset_type", "")
    same_type = 1.0 if type_u == type_v else 0.0
    type_pair = 0  # encode type pair
    if {type_u, type_v} == {"Data Table", "Data Field"}:
        type_pair = 1
    elif {type_u, type_v} == {"Data Job", "Data Field"}:
        type_pair = 2
    elif {type_u, type_v} == {"Data Table", "Data Job"}:
        type_pair = 3

    structural = np.array([
        cosine_sim, deg_u_in, deg_u_out, deg_v_in, deg_v_out,
        common_neighbors, jaccard, same_type, type_pair
    ])

    return np.concatenate([hadamard, l1, l2, avg, structural])


def link_prediction(G, embeddings, dlg_name, output_dir):
    """Train a link predictor and evaluate."""
    print(f"  [{dlg_name}] Link prediction...")

    pos_edges = list(G.edges())
    neg_edges = generate_negative_edges(G, len(pos_edges))
    print(f"    Positive edges: {len(pos_edges)}, Negative edges: {len(neg_edges)}")

    # Build feature matrix
    X, y = [], []
    for u, v in pos_edges:
        feat = edge_features(G, embeddings, u, v)
        if feat is not None:
            X.append(feat)
            y.append(1)
    for u, v in neg_edges:
        feat = edge_features(G, embeddings, u, v)
        if feat is not None:
            X.append(feat)
            y.append(0)

    X = np.array(X)
    y = np.array(y)
    print(f"    Feature matrix: {X.shape}")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

    # Random Forest (handles non-linear patterns better)
    clf = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    print(f"    Accuracy:  {acc:.4f}")
    print(f"    Precision: {prec:.4f}")
    print(f"    Recall:    {rec:.4f}")
    print(f"    F1-score:  {f1:.4f}")
    print(f"    AUC-ROC:   {auc:.4f}")

    results = {"dlg": dlg_name, "acc": acc, "prec": prec, "rec": rec, "f1": f1, "auc": auc}

    # --- ROC Curve ---
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(8, 7))
    dark_style(fig, ax)
    ax.plot(fpr, tpr, color="#42A5F5", linewidth=2, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], color="#555555", linestyle="--", linewidth=1)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(f"{dlg_name} — Link Prediction ROC Curve", color="white", fontsize=14, fontweight="bold")
    ax.legend(facecolor="#2D2D2D", edgecolor="white", labelcolor="white", fontsize=12)
    plt.tight_layout()
    path = os.path.join(output_dir, f"{dlg_name}-roc.png")
    plt.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close()
    print(f"    Saved: {path}")

    # --- Confusion Matrix ---
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    dark_style(fig, ax)
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white", fontsize=16, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["No Edge", "Edge"], color="white")
    ax.set_yticklabels(["No Edge", "Edge"], color="white")
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(f"{dlg_name} — Confusion Matrix", color="white", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(output_dir, f"{dlg_name}-confusion.png")
    plt.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close()
    print(f"    Saved: {path}")

    return results


# ============================================================
# Summary chart: compare all DLGs
# ============================================================

def plot_summary(all_results, output_dir):
    """Bar chart comparing link prediction metrics across DLGs."""
    print("\nGenerating phase2_summary.png...")
    dlg_names = [r["dlg"] for r in all_results]
    metric_names = ["acc", "prec", "rec", "f1", "auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]
    colors = ["#42A5F5", "#66BB6A", "#FFA726", "#EF5350", "#AB47BC"]

    x = np.arange(len(dlg_names))
    n_metrics = len(metric_names)
    w = 0.8 / n_metrics

    fig, ax = plt.subplots(figsize=(18, 7))
    dark_style(fig, ax)

    for i, (mn, ml, c) in enumerate(zip(metric_names, metric_labels, colors)):
        vals = [r[mn] for r in all_results]
        ax.bar(x + i * w - 0.4 + w/2, vals, w, color=c, label=ml, edgecolor="white", linewidth=0.3)

    ax.set_xticks(x)
    ax.set_xticklabels(dlg_names, rotation=45, ha="right", color="white")
    ax.set_ylabel("Score", fontsize=12)
    ax.set_ylim(0, 1.1)
    ax.set_title("Phase 2 — Link Prediction Results per DLG", color="white", fontsize=16, fontweight="bold")
    ax.legend(facecolor="#2D2D2D", edgecolor="white", labelcolor="white", fontsize=10,
              loc="lower right")
    ax.axhline(y=1.0, color="#555555", linestyle="--", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "phase2_summary.png")
    plt.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Saved: {path}")


# ============================================================
# Main
# ============================================================

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(base_dir, "graphs")
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 80)
    print("  PHASE 2 – GRAPH INTELLIGENCE")
    print("=" * 80)

    # Process small DLGs (fast) + one medium for comparison
    target_dlgs = sorted(SMALL_DLGS)
    print(f"\n  Target DLGs: {target_dlgs}")
    print(f"  (Small scale only for tractable computation)\n")

    all_results = []

    for dlg_name in target_dlgs:
        print(f"\n{'─'*60}")
        print(f"  {dlg_name} ({SCALE[dlg_name]}) — {get_domain(dlg_name)}")
        print(f"{'─'*60}")

        # Load graph
        G = load_and_build(base_dir, dlg_name)
        print(f"  Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

        # Step 1: Embeddings
        embeddings, model = compute_embeddings(G, dlg_name)

        # Step 2: Visualization
        visualize_embeddings(G, embeddings, dlg_name, output_dir)

        # Step 3: Link prediction
        results = link_prediction(G, embeddings, dlg_name, output_dir)
        all_results.append(results)

    # Summary
    plot_summary(all_results, output_dir)

    # Print final summary
    print(f"\n{'='*80}")
    print("  PHASE 2 RESULTS SUMMARY")
    print(f"{'='*80}")
    print(f"{'DLG':<8} {'Domain':<25} {'Acc':>7} {'Prec':>7} {'Recall':>7} {'F1':>7} {'AUC':>7}")
    print("-" * 72)
    for r in all_results:
        domain = get_domain(r["dlg"])
        print(f"{r['dlg']:<8} {domain:<25} {r['acc']:>7.4f} {r['prec']:>7.4f} {r['rec']:>7.4f} {r['f1']:>7.4f} {r['auc']:>7.4f}")

    print(f"\n{'='*80}")
    print("  PHASE 2 STATUS: COMPLETE")
    print(f"{'='*80}")
    print("  Done: Node2Vec embeddings computed")
    print("  Done: t-SNE visualizations generated")
    print("  Done: Link prediction (Logistic Regression)")
    print("  Done: ROC curves + Confusion matrices")
    print()
    print("  NEXT: Phase 3 – Graph RAG")
    print("    -> Subgraph extraction")
    print("    -> Textual transformation")
    print("    -> LLM integration")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
