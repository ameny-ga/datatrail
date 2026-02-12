"""
==========================================================================
  TEST RAG — Tests interactifs du pipeline Graph RAG
==========================================================================

Ce script teste le système RAG (Retrieval-Augmented Generation) avec des
questions variées sur les graphes de lignée de données (DLG).

Pour chaque question :
  1. Charge le graphe DLG correspondant
  2. Extrait le sous-graphe pertinent (k-hop neighborhood)
  3. Transforme le sous-graphe en texte structuré (contexte)
  4. Construit le prompt RAG et appelle le LLM (Groq)
  5. Affiche la réponse et évalue la pertinence

Usage:
  python test_rag.py
==========================================================================
"""

import json
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

import networkx as nx

# ── Load .env file if present ──
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

# ── Configuration ──
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Multi-LLM Configuration ──
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")

# Models rotation: each question cycles through these providers
LLM_PROVIDERS = [
    {
        "name": "Groq/Kimi-K2",
        "type": "groq",
        "api_key": GROQ_API_KEY,
        "model": "moonshotai/kimi-k2-instruct-0905",
        "max_tokens": 400,
        "temperature": 0.3,
    },
    {
        "name": "DeepSeek",
        "type": "deepseek",
        "api_key": DEEPSEEK_API_KEY,
        "model": "deepseek-chat",
        "max_tokens": 400,
        "temperature": 0.3,
    },
    {
        "name": "Groq/Llama-3.1",
        "type": "groq",
        "api_key": GROQ_API_KEY,
        "model": "llama-3.1-8b-instant",
        "max_tokens": 400,
        "temperature": 0.3,
    },
]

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

# Faker-style readable names for asset_ids (same as generate_qa_dataset.py)
DOMAIN_TABLE_PREFIXES = {
    "Cloud Infrastructure": [
        "vm_instances", "cloud_storage", "network_config", "load_balancer",
        "firewall_rules", "container_registry", "dns_records", "ssl_certificates",
        "auto_scaling", "cloud_functions", "iam_policies", "vpc_subnets",
        "disk_snapshots", "cluster_nodes", "service_accounts", "api_gateway",
        "cdn_endpoints", "monitoring_alerts", "log_archives", "billing_usage",
    ],
    "Customer Service": [
        "customer_tickets", "agent_performance", "chat_transcripts", "survey_results",
        "escalation_queue", "knowledge_base", "sla_metrics", "customer_profiles",
        "call_recordings", "feedback_scores", "resolution_times", "contact_history",
        "product_returns", "warranty_claims", "live_chat_sessions", "email_templates",
        "satisfaction_index", "case_categories", "response_templates", "agent_roster",
    ],
    "Operation Analysis": [
        "production_metrics", "supply_chain", "inventory_levels", "quality_control",
        "maintenance_logs", "shift_schedules", "equipment_status", "yield_analysis",
        "order_fulfillment", "vendor_contracts", "warehouse_stock", "delivery_routes",
        "cost_analysis", "procurement_orders", "safety_incidents", "capacity_planning",
        "resource_allocation", "process_efficiency", "downtime_tracker", "kpi_dashboard",
    ],
}

DOMAIN_FIELD_NAMES = {
    "Cloud Infrastructure": [
        "instance_id", "region", "availability_zone", "cpu_utilization", "memory_gb",
        "disk_iops", "network_throughput", "public_ip", "private_ip", "status",
        "created_at", "updated_at", "owner", "cost_per_hour", "tags",
        "encryption_key", "backup_schedule", "ttl_seconds", "protocol", "port",
    ],
    "Customer Service": [
        "ticket_id", "customer_id", "agent_id", "priority", "status",
        "created_date", "resolved_date", "category", "subcategory", "channel",
        "first_response_time", "satisfaction_score", "escalated", "language",
        "contact_email", "phone_number", "product_name", "issue_description",
        "resolution_notes", "sla_breached",
    ],
    "Operation Analysis": [
        "batch_id", "production_line", "output_quantity", "defect_rate", "shift",
        "operator_id", "machine_id", "start_time", "end_time", "duration_minutes",
        "raw_material_cost", "energy_consumption", "waste_percentage", "unit_cost",
        "order_id", "supplier_code", "delivery_date", "inspection_result",
        "temperature_celsius", "humidity_percent",
    ],
}

DOMAIN_JOB_NAMES = {
    "Cloud Infrastructure": [
        "sync_vm_metadata", "aggregate_billing", "refresh_dns_cache",
        "rotate_ssl_certs", "snapshot_disks", "update_firewall_rules",
        "scale_cluster_nodes", "archive_old_logs", "replicate_storage",
        "compute_network_stats",
    ],
    "Customer Service": [
        "import_new_tickets", "calculate_sla_metrics", "merge_customer_profiles",
        "aggregate_survey_data", "enrich_contact_info", "generate_agent_report",
        "classify_ticket_category", "detect_duplicate_tickets", "export_feedback",
        "sync_knowledge_base",
    ],
    "Operation Analysis": [
        "aggregate_daily_output", "compute_defect_rates", "update_inventory_levels",
        "calculate_oee_metrics", "sync_vendor_data", "generate_shift_report",
        "forecast_demand", "optimize_routes", "consolidate_procurement",
        "refresh_kpi_dashboard",
    ],
}


# ========================================================================
# GRAPH LOADING & NAME ASSIGNMENT
# ========================================================================

def get_domain(dlg_name):
    for domain, dlg_list in DOMAINS.items():
        if dlg_name in dlg_list:
            return domain
    return "Unknown"


def load_graph(dlg_name):
    """Load DLG from JSON files and build a DiGraph."""
    node_path = os.path.join(BASE_DIR, "Node", f"{dlg_name}-node.json")
    edge_path = os.path.join(BASE_DIR, "Edge", f"{dlg_name}-edge.json")

    if not os.path.isfile(node_path) or not os.path.isfile(edge_path):
        return None

    with open(node_path, 'r', encoding='utf-8') as f:
        raw = json.load(f)
    nodes = raw.get("nodes", []) if isinstance(raw, dict) else raw

    with open(edge_path, 'r', encoding='utf-8') as f:
        raw = json.load(f)
    edges = raw.get("edges", []) if isinstance(raw, dict) else raw

    G = nx.DiGraph()
    for n in nodes:
        G.add_node(n["asset_id"], asset_type=n.get("asset_type", "Unknown"))
    for e in edges:
        G.add_edge(e["source"], e["target"],
                    relation_type=e.get("relation_type", "Unknown"))
    return G


def assign_readable_names(G, dlg_name):
    """Assign human-readable names to nodes based on their type and domain."""
    domain = get_domain(dlg_name)
    table_names = list(DOMAIN_TABLE_PREFIXES.get(domain, ["table"]))
    field_names = list(DOMAIN_FIELD_NAMES.get(domain, ["field"]))
    job_names = list(DOMAIN_JOB_NAMES.get(domain, ["job"]))

    table_idx, field_idx, job_idx = 0, 0, 0
    name_map = {}

    # Sort by degree to assign more recognizable names to more connected nodes
    sorted_nodes = sorted(G.nodes(), key=lambda n: G.degree(n), reverse=True)

    for node in sorted_nodes:
        asset_type = G.nodes[node].get("asset_type", "Unknown")
        if asset_type == "Data Table":
            if table_idx < len(table_names):
                name = table_names[table_idx]
            else:
                name = f"table_{table_idx + 1}"
            table_idx += 1
        elif asset_type == "Data Job":
            if job_idx < len(job_names):
                name = job_names[job_idx]
            else:
                name = f"job_{job_idx + 1}"
            job_idx += 1
        elif asset_type == "Data Field":
            if field_idx < len(field_names):
                name = field_names[field_idx]
            else:
                suffix = f"_{(field_idx // len(field_names)) + 1}" if field_idx >= len(field_names) else ""
                base_name = field_names[field_idx % len(field_names)]
                name = f"{base_name}{suffix}"
            field_idx += 1
        else:
            name = f"unknown_{node[:8]}"

        name_map[node] = name
        G.nodes[node]["readable_name"] = name

    return name_map


# ========================================================================
# SUBGRAPH EXTRACTION
# ========================================================================

def extract_subgraph(G, query_node, k=2, max_nodes=200):
    """Extract k-hop neighborhood subgraph around a query node."""
    if query_node not in G:
        return None, {"error": f"Node '{query_node}' not found"}

    neighborhood = {query_node}
    node_info = {query_node: {"hop": 0, "direction": "center"}}

    # Downstream
    frontier = {query_node}
    for hop in range(1, k + 1):
        next_f = set()
        for n in frontier:
            for s in G.successors(n):
                if s not in neighborhood:
                    neighborhood.add(s)
                    next_f.add(s)
                    node_info[s] = {"hop": hop, "direction": "downstream"}
        frontier = next_f
        if len(neighborhood) > max_nodes:
            break

    # Upstream
    frontier = {query_node}
    for hop in range(1, k + 1):
        next_f = set()
        for n in frontier:
            for p in G.predecessors(n):
                if p not in neighborhood:
                    neighborhood.add(p)
                    next_f.add(p)
                    if p not in node_info:
                        node_info[p] = {"hop": hop, "direction": "upstream"}
        frontier = next_f
        if len(neighborhood) > max_nodes:
            break

    subgraph = G.subgraph(neighborhood).copy()
    metadata = {
        "query_node": query_node,
        "query_type": G.nodes[query_node].get("asset_type", "Unknown"),
        "k_hops": k,
        "subgraph_nodes": subgraph.number_of_nodes(),
        "subgraph_edges": subgraph.number_of_edges(),
        "node_info": node_info,
    }
    return subgraph, metadata


# ========================================================================
# CONTEXT GENERATION (text from subgraph)
# ========================================================================

def subgraph_to_context(G_sub, metadata, dlg_name, name_map):
    """Convert subgraph to structured text context with readable names."""
    query_node = metadata["query_node"]
    query_type = metadata["query_type"]
    query_name = name_map.get(query_node, query_node[:12])
    domain = get_domain(dlg_name)

    lines = []
    lines.append(f"=== Subgraph Context: {dlg_name} — {domain} ===")
    lines.append(f"Center Node: {query_type} '{query_name}'")
    lines.append(f"Subgraph: {metadata['subgraph_nodes']} nodes, "
                 f"{metadata['subgraph_edges']} edges")
    lines.append("")

    # List edges with readable names
    for u, v, edata in G_sub.edges(data=True):
        u_type = G_sub.nodes[u].get("asset_type", "?")
        v_type = G_sub.nodes[v].get("asset_type", "?")
        u_name = name_map.get(u, u[:12])
        v_name = name_map.get(v, v[:12])
        rel = edata.get("relation_type", "?")
        lines.append(f"  {u_type} '{u_name}' --[{rel}]--> {v_type} '{v_name}'")

    return "\n".join(lines)


def full_graph_context(G, dlg_name, name_map):
    """Generate a full overview context for the entire DLG."""
    domain = get_domain(dlg_name)
    scale = SCALE.get(dlg_name, "Unknown")

    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()

    # Count types
    type_counts = {}
    for n in G.nodes():
        t = G.nodes[n].get("asset_type", "Unknown")
        type_counts[t] = type_counts.get(t, 0) + 1

    rel_counts = {}
    for u, v in G.edges():
        r = G.edges[u, v].get("relation_type", "Unknown")
        rel_counts[r] = rel_counts.get(r, 0) + 1

    is_dag = nx.is_directed_acyclic_graph(G)
    wcc = nx.number_weakly_connected_components(G)
    density = nx.density(G)

    lines = []
    lines.append(f"=== Data Lineage Graph: {dlg_name} ===")
    lines.append(f"Domain: {domain}")
    lines.append(f"Scale: {scale}")
    lines.append(f"Total Nodes: {n_nodes} | Total Edges: {n_edges}")
    lines.append(f"Data Tables: {type_counts.get('Data Table', 0)} | "
                 f"Data Jobs: {type_counts.get('Data Job', 0)} | "
                 f"Data Fields: {type_counts.get('Data Field', 0)}")
    lines.append(f"PARENT_CHILD: {rel_counts.get('PARENT_CHILD', 0)} | "
                 f"DATA_FLOW: {rel_counts.get('DATA_FLOW', 0)}")
    lines.append(f"Density: {density:.6f} | DAG: {'Yes' if is_dag else 'No'}")
    lines.append(f"Weakly Connected Components: {wcc}")
    lines.append("")

    # Tables & their connections
    lines.append("--- Tables and their Fields ---")
    tables = [(n, G.nodes[n]) for n in G.nodes()
              if G.nodes[n].get("asset_type") == "Data Table"]
    tables.sort(key=lambda x: G.out_degree(x[0]), reverse=True)

    for node, ndata in tables[:15]:
        tname = name_map.get(node, node[:12])
        in_d = G.in_degree(node)
        out_d = G.out_degree(node)
        lines.append(f"\n  Table: {tname} (in={in_d}, out={out_d})")

        # Incoming DATA_FLOW
        for pred in G.predecessors(node):
            edata = G.edges[pred, node]
            if edata.get("relation_type") == "DATA_FLOW":
                pname = name_map.get(pred, pred[:12])
                ptype = G.nodes[pred].get("asset_type", "?")
                lines.append(f"    ← from {ptype} '{pname}' via DATA_FLOW")

        # Outgoing to Data Jobs
        for succ in G.successors(node):
            edata = G.edges[node, succ]
            if edata.get("relation_type") == "DATA_FLOW":
                sname = name_map.get(succ, succ[:12])
                stype = G.nodes[succ].get("asset_type", "?")
                lines.append(f"    → to {stype} '{sname}' via DATA_FLOW")

        # Fields (children)
        fields = [s for s in G.successors(node)
                  if G.edges[node, s].get("relation_type") == "PARENT_CHILD"]
        if fields:
            field_names_list = [name_map.get(f, f[:12]) for f in fields[:10]]
            lines.append(f"    → {len(fields)} fields: {', '.join(field_names_list)}")
            if len(fields) > 10:
                lines.append(f"      ... +{len(fields) - 10} more fields")

    # Data Jobs
    lines.append("\n--- Data Jobs (ETL Processes) ---")
    jobs = [(n, G.nodes[n]) for n in G.nodes()
            if G.nodes[n].get("asset_type") == "Data Job"]
    jobs.sort(key=lambda x: G.degree(x[0]), reverse=True)

    for node, ndata in jobs[:10]:
        jname = name_map.get(node, node[:12])
        deg = G.degree(node)
        lines.append(f"\n  Job: {jname} (degree={deg})")
        for pred in G.predecessors(node):
            pname = name_map.get(pred, pred[:12])
            ptype = G.nodes[pred].get("asset_type", "?")
            lines.append(f"    ← reads {ptype} '{pname}' (DATA_FLOW)")
        for succ in G.successors(node):
            sname = name_map.get(succ, succ[:12])
            stype = G.nodes[succ].get("asset_type", "?")
            lines.append(f"    → writes {stype} '{sname}' (DATA_FLOW)")

    return "\n".join(lines)


# ========================================================================
# LLM CALLS — Multi-Provider with Rotation & Failover
# ========================================================================

def _call_groq(provider, system_prompt, user_prompt):
    """Call a model via the Groq API (supports Llama, Kimi-K2, etc.)."""
    from groq import Groq
    client = Groq(api_key=provider["api_key"])
    response = client.chat.completions.create(
        model=provider["model"],
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=provider.get("max_tokens", 512),
        temperature=provider.get("temperature", 0.3),
        top_p=0.95,
    )
    answer = response.choices[0].message.content.strip()
    tokens = 0
    if response.usage:
        tokens = response.usage.prompt_tokens + response.usage.completion_tokens
    return answer, tokens


def _call_deepseek(provider, system_prompt, user_prompt):
    """Call DeepSeek API (OpenAI-compatible endpoint)."""
    from openai import OpenAI
    client = OpenAI(
        api_key=provider["api_key"],
        base_url="https://api.deepseek.com"
    )
    response = client.chat.completions.create(
        model=provider["model"],
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=provider.get("max_tokens", 1024),
        temperature=provider.get("temperature", 0.3),
    )
    answer = response.choices[0].message.content.strip()
    tokens = 0
    if response.usage:
        tokens = response.usage.prompt_tokens + response.usage.completion_tokens
    return answer, tokens


# Track which provider to use next (round-robin)
_provider_index = 0


def call_llm(context, question, domain, dlg_name):
    """
    Call LLM with multi-provider rotation and automatic failover.

    Strategy:
      - Round-robin across LLM_PROVIDERS for each question
      - If the primary provider fails, try the next ones
      - Returns (answer, tokens, provider_name)
    """
    global _provider_index

    system_prompt = (
        f"You are a Data Lineage Expert AI assistant specialized in {domain}. "
        f"You analyze data lineage graphs for {dlg_name}.\n\n"
        f"Rules:\n"
        f"- Answer STRICTLY from the provided context.\n"
        f"- Always mention asset types: Data Table, Data Job, Data Field.\n"
        f"- Always mention relationship types: PARENT_CHILD, DATA_FLOW.\n"
        f"- Keep your answer SHORT (max 5-8 sentences).\n"
        f"- Use concrete numbers and names from the context."
    )

    max_ctx_chars = 6000
    if len(context) > max_ctx_chars:
        context = context[:max_ctx_chars] + "\n... [context truncated]"

    user_prompt = (
        f"### CONTEXT ###\n{context}\n\n"
        f"### QUESTION ###\n{question}\n\n"
        f"### ANSWER ###"
    )

    # Try providers in round-robin order with failover
    n_providers = len(LLM_PROVIDERS)
    for attempt in range(n_providers):
        idx = (_provider_index + attempt) % n_providers
        provider = LLM_PROVIDERS[idx]
        try:
            if provider["type"] == "groq":
                answer, tokens = _call_groq(provider, system_prompt, user_prompt)
            elif provider["type"] == "deepseek":
                answer, tokens = _call_deepseek(provider, system_prompt, user_prompt)
            else:
                continue

            # Success — advance the round-robin index for next call
            _provider_index = (idx + 1) % n_providers
            return answer, tokens, provider["name"]

        except Exception as e:
            print(f"\n      ⚠ {provider['name']} échoué: {str(e)[:120]}")
            if attempt < n_providers - 1:
                print(f"      → Basculement vers le provider suivant...")
            continue

    return "[ERREUR LLM] Tous les providers ont échoué.", 0, "none"


# ========================================================================
# TEST QUESTIONS DEFINITION
# ========================================================================

TEST_QUESTIONS = [
    # ── ANOMALY DETECTION — Customer Service ──
    {
        "dlg": "DLG7",
        "question": "Liste les Data Tables et Data Jobs de ce graphe. "
                    "Y a-t-il des nœuds isolés ou faiblement connectés "
                    "qui pourraient être des anomalies ?",
        "category": "anomaly_detection",
        "context_type": "full",
        "expected_keywords": ["Data Table", "Data Job", "Data Field", "PARENT_CHILD"],
    },
    {
        "dlg": "DLG7",
        "question": "Décris les relations DATA_FLOW dans ce graphe. "
                    "Quels Data Jobs lisent et écrivent vers quelles Data Tables ?",
        "category": "anomaly_detection",
        "context_type": "full",
        "expected_keywords": ["Data Job", "DATA_FLOW", "Data Table"],
    },
    {
        "dlg": "DLG8",
        "question": "Ce graphe est-il un DAG ? Combien de composantes connexes a-t-il ? "
                    "Y a-t-il des ruptures de flux DATA_FLOW entre les Data Tables ?",
        "category": "anomaly_detection",
        "context_type": "full",
        "expected_keywords": ["DAG", "Data Table", "DATA_FLOW"],
    },
    {
        "dlg": "DLG9",
        "question": "Quels Data Jobs sont les plus connectés dans ce graphe ? "
                    "Si un de ces jobs tombe en panne, combien de Data Tables "
                    "en aval seraient impactées via DATA_FLOW ?",
        "category": "anomaly_detection",
        "context_type": "full",
        "expected_keywords": ["Data Job", "DATA_FLOW", "Data Table"],
    },
    {
        "dlg": "DLG8",
        "question": "Décris le sous-graphe autour de ce Data Job. "
                    "Quelles Data Tables lit-il et vers quelles tables écrit-il "
                    "via DATA_FLOW ?",
        "category": "anomaly_detection",
        "context_type": "subgraph",
        "query_type": "Data Job",
        "expected_keywords": ["Data Job", "DATA_FLOW", "Data Table"],
    },

    # ── PREDICTION — Customer Service ──
    {
        "dlg": "DLG7",
        "question": "Quelles Data Tables reçoivent le plus de données via DATA_FLOW ? "
                    "Ces tables sont-elles susceptibles d'être des goulots "
                    "d'étranglement si le volume de tickets client augmente ?",
        "category": "prediction",
        "context_type": "full",
        "expected_keywords": ["Data Table", "DATA_FLOW", "Data Job"],
    },
    {
        "dlg": "DLG9",
        "question": "Combien de Data Tables, Data Fields et Data Jobs contient ce graphe ? "
                    "Quel est le ratio PARENT_CHILD vs DATA_FLOW ? "
                    "Ce ratio indique-t-il un pipeline bien structuré ?",
        "category": "prediction",
        "context_type": "full",
        "expected_keywords": ["Data Table", "Data Field", "Data Job", "PARENT_CHILD", "DATA_FLOW"],
    },
    {
        "dlg": "DLG10",
        "question": "Liste les Data Tables avec le plus de connexions (degré élevé). "
                    "Ces hubs sont-ils des points de défaillance critiques "
                    "pour le pipeline DATA_FLOW du service client ?",
        "category": "prediction",
        "context_type": "full",
        "expected_keywords": ["Data Table", "DATA_FLOW", "Data Job"],
    },
    {
        "dlg": "DLG7",
        "question": "Décris la structure PARENT_CHILD autour de cette Data Table. "
                    "Combien de Data Fields lui sont rattachés ? "
                    "Y a-t-il des flux DATA_FLOW entrants ou sortants ?",
        "category": "prediction",
        "context_type": "subgraph",
        "query_type": "Data Table",
        "expected_keywords": ["Data Table", "Data Field", "PARENT_CHILD", "DATA_FLOW"],
    },
]


# ========================================================================
# MAIN — Run RAG tests
# ========================================================================

def main():
    print("=" * 80)
    print("  TEST RAG — Évaluation du pipeline Graph RAG")
    print("=" * 80)

    # Verify LLM packages are available
    missing_pkgs = []
    try:
        from groq import Groq
        print("\n  ✓ Package groq disponible")
    except ImportError:
        missing_pkgs.append("groq")
        print("\n  ✗ Package groq non installé")

    try:
        from openai import OpenAI
        print("  ✓ Package openai disponible (pour DeepSeek)")
    except ImportError:
        missing_pkgs.append("openai")
        print("  ✗ Package openai non installé")

    if len(missing_pkgs) == 2:
        print(f"\n  ✗ Aucun package LLM disponible. Exécutez: pip install {' '.join(missing_pkgs)}")
        sys.exit(1)
    elif missing_pkgs:
        print(f"  ⚠ Package(s) manquant(s): {', '.join(missing_pkgs)} — certains providers seront ignorés")

    # Cache loaded graphs
    graph_cache = {}
    name_map_cache = {}
    results = []

    total_questions = len(TEST_QUESTIONS)
    print(f"  ✓ {total_questions} questions de test préparées")
    print(f"  ✓ Providers LLM: {', '.join(p['name'] for p in LLM_PROVIDERS)}")
    print(f"  ✓ Rotation round-robin avec failover automatique")
    print(f"\n{'─' * 80}")

    for idx, test in enumerate(TEST_QUESTIONS, 1):
        dlg = test["dlg"]
        question = test["question"]
        category = test["category"]
        context_type = test["context_type"]
        expected_kw = test.get("expected_keywords", [])

        print(f"\n  ╔═══ Question {idx}/{total_questions} ═══╗")
        print(f"  ║ DLG: {dlg} | Catégorie: {category} | Contexte: {context_type}")
        print(f"  ║ Q: {question[:80]}{'...' if len(question) > 80 else ''}")
        print(f"  ╚{'═' * 40}╝")

        # Load graph (with cache)
        if dlg not in graph_cache:
            print(f"    Chargement de {dlg}...", end=" ")
            G = load_graph(dlg)
            if G is None:
                print("✗ Impossible de charger le graphe")
                results.append({"idx": idx, "dlg": dlg, "status": "SKIP", "reason": "load_error"})
                continue
            name_map = assign_readable_names(G, dlg)
            graph_cache[dlg] = G
            name_map_cache[dlg] = name_map
            print(f"✓ ({G.number_of_nodes()} nœuds, {G.number_of_edges()} arêtes)")
        else:
            G = graph_cache[dlg]
            name_map = name_map_cache[dlg]

        # Generate context
        domain = get_domain(dlg)
        if context_type == "full":
            context = full_graph_context(G, dlg, name_map)
        elif context_type == "subgraph":
            query_type = test.get("query_type", "Data Table")
            # Find a node of the requested type
            candidates = [(n, G.degree(n)) for n in G.nodes()
                          if G.nodes[n].get("asset_type") == query_type]
            if not candidates:
                print(f"    ✗ Aucun nœud de type '{query_type}' trouvé")
                results.append({"idx": idx, "dlg": dlg, "status": "SKIP", "reason": "no_node"})
                continue
            candidates.sort(key=lambda x: x[1], reverse=True)
            query_node = candidates[0][0]
            query_name = name_map.get(query_node, query_node[:12])
            print(f"    Nœud requête: {query_type} '{query_name}' (degree={candidates[0][1]})")

            G_sub, metadata = extract_subgraph(G, query_node, k=2)
            if G_sub is None:
                print(f"    ✗ Extraction échouée")
                results.append({"idx": idx, "dlg": dlg, "status": "SKIP", "reason": "extract_error"})
                continue
            context = subgraph_to_context(G_sub, metadata, dlg, name_map)
            print(f"    Sous-graphe: {metadata['subgraph_nodes']} nœuds, "
                  f"{metadata['subgraph_edges']} arêtes")
        else:
            context = full_graph_context(G, dlg, name_map)

        print(f"    Contexte: {len(context)} caractères")

        # Call LLM (multi-provider rotation)
        print(f"    Appel LLM...", end=" ", flush=True)
        start_time = time.time()
        answer, tokens, provider_name = call_llm(context, question, domain, dlg)
        elapsed = time.time() - start_time
        print(f"✓ [{provider_name}] ({elapsed:.1f}s, {tokens} tokens)")

        # Check expected keywords
        answer_lower = answer.lower()
        found_kw = [kw for kw in expected_kw if kw.lower() in answer_lower]
        missing_kw = [kw for kw in expected_kw if kw.lower() not in answer_lower]
        kw_score = len(found_kw) / max(len(expected_kw), 1) * 100

        # Display answer
        print(f"\n    {'─' * 60}")
        print(f"    RÉPONSE:")
        print(f"    {'─' * 60}")
        # Indent and wrap answer
        for line in answer.split('\n'):
            if line.strip():
                print(f"    {line}")
        print(f"    {'─' * 60}")

        # Evaluation
        print(f"\n    ÉVALUATION:")
        print(f"      Mots-clés trouvés: {len(found_kw)}/{len(expected_kw)} "
              f"({kw_score:.0f}%)")
        if found_kw:
            print(f"      ✓ Trouvés: {', '.join(found_kw)}")
        if missing_kw:
            print(f"      ✗ Manquants: {', '.join(missing_kw)}")

        is_error = answer.startswith("[ERREUR")
        status = "ERROR" if is_error else ("PASS" if kw_score >= 50 else "WARN")
        print(f"      Statut: {status}")

        results.append({
            "idx": idx,
            "dlg": dlg,
            "category": category,
            "context_type": context_type,
            "status": status,
            "kw_score": kw_score,
            "tokens": tokens,
            "elapsed": elapsed,
            "answer_length": len(answer),
            "provider": provider_name,
        })

        # Rate limiting between API calls
        time.sleep(3)

    # ====================================================================
    # SUMMARY
    # ====================================================================
    print(f"\n\n{'=' * 80}")
    print("  RÉSUMÉ DES TESTS RAG")
    print(f"{'=' * 80}")

    total = len(results)
    passed = sum(1 for r in results if r["status"] == "PASS")
    warned = sum(1 for r in results if r["status"] == "WARN")
    errors = sum(1 for r in results if r["status"] == "ERROR")
    skipped = sum(1 for r in results if r["status"] == "SKIP")

    print(f"\n  {'Test':<6} {'DLG':<6} {'Catégorie':<20} {'Provider':<18} "
          f"{'Score KW':>10} {'Tokens':>8} {'Temps':>8} {'Statut':>8}")
    print(f"  {'─' * 95}")

    for r in results:
        score_str = f"{r.get('kw_score', 0):.0f}%" if "kw_score" in r else "N/A"
        tok_str = str(r.get('tokens', 'N/A'))
        time_str = f"{r.get('elapsed', 0):.1f}s" if "elapsed" in r else "N/A"
        prov_str = r.get('provider', 'N/A')
        status_icon = {"PASS": "✓", "WARN": "⚠", "ERROR": "✗", "SKIP": "⊘"}.get(r["status"], "?")
        print(f"  #{r['idx']:<5} {r['dlg']:<6} {r.get('category', 'N/A'):<20} "
              f"{prov_str:<18} {score_str:>10} "
              f"{tok_str:>8} {time_str:>8} {status_icon} {r['status']}")

    print(f"\n  {'─' * 95}")
    print(f"  Total: {total} | ✓ PASS: {passed} | ⚠ WARN: {warned} | "
          f"✗ ERROR: {errors} | ⊘ SKIP: {skipped}")

    total_tokens = sum(r.get("tokens", 0) for r in results)
    avg_time = sum(r.get("elapsed", 0) for r in results) / max(total - skipped, 1)
    print(f"  Tokens totaux: {total_tokens} | Temps moyen: {avg_time:.1f}s")

    # Stats per provider
    provider_stats = {}
    for r in results:
        p = r.get("provider", "N/A")
        if p not in provider_stats:
            provider_stats[p] = {"count": 0, "tokens": 0, "pass": 0}
        provider_stats[p]["count"] += 1
        provider_stats[p]["tokens"] += r.get("tokens", 0)
        if r["status"] == "PASS":
            provider_stats[p]["pass"] += 1

    print(f"\n  Stats par provider :")
    for p, s in provider_stats.items():
        rate = (s['pass'] / max(s['count'], 1)) * 100
        print(f"    {p:<20} : {s['count']} appels, {s['tokens']:,} tokens, "
              f"{rate:.0f}% PASS")

    success_rate = (passed / max(total - skipped, 1)) * 100
    print(f"\n  Taux de réussite global (PASS): {success_rate:.0f}%")

    if success_rate >= 80:
        print("  ✓ Le RAG fonctionne bien !")
    elif success_rate >= 50:
        print("  ⚠ Le RAG fonctionne partiellement, quelques réponses manquent de précision.")
    else:
        print("  ✗ Le RAG nécessite des améliorations.")

    print(f"\n{'=' * 80}")


if __name__ == "__main__":
    main()
