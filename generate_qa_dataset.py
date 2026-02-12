"""
==========================================================================
  PHASE 4 — Étape 1 : Génération du Dataset QA (Multi-LLM)
==========================================================================

Ce script génère un dataset QA pour le fine-tuning d'un LLM spécialisé
en Data Lineage, en combinant :

  1. Les VRAIES données de graphe (Node/ et Edge/) pour la structure
  2. La bibliothèque FAKER pour enrichir les noms (tables, champs, jobs)
     avec des noms réalistes et lisibles propres à chaque domaine
  3. PLUSIEURS LLMs en rotation pour générer les réponses :
     - Groq  (llama-3.3-70b-versatile)  — rapide, tier gratuit généreux
     - Gemini (gemini-2.0-flash)         — backup si Groq en quota

  Stratégie multi-LLM :
    • Alternance round-robin entre les providers disponibles
    • Si un provider retourne une erreur 429 (quota), il est temporairement
      désactivé et le suivant prend le relais
    • Si TOUS les providers sont en quota, attente puis retry
    • Le provider utilisé est enregistré dans chaque entrée du dataset

Chaque DLG est traité en respectant son domaine et son contexte :
  - Cloud Infrastructure (DLG1–DLG6)  : 298–13840 nœuds
  - Customer Service     (DLG7–DLG12) : 546–5645 nœuds
  - Operation Analysis   (DLG13–DLG18): 453–17085 nœuds

Structure du dataset généré (qa_dataset.jsonl) — chaque ligne :
  {
    "dlg":        "DLG1",
    "domain":     "Cloud Infrastructure",
    "scale":      "Small",
    "query_id":   "q01",
    "category":   "table_lineage",
    "context":    "... texte du sous-graphe avec noms Faker ...",
    "question":   "... question générée ...",
    "answer":     "... réponse du LLM ...",
    "model":      "llama-3.3-70b-versatile",
    "provider":   "groq",
    "tokens":     1234
  }

Pré-requis:
  pip install google-generativeai groq faker networkx

Usage:
  .venv\\Scripts\\python generate_qa_dataset.py

==========================================================================
"""

import json
import os
import sys
import time
import random
import warnings
warnings.filterwarnings("ignore")

import networkx as nx
from faker import Faker
from dotenv import load_dotenv


# ========================================================================
# CONFIGURATION
# ========================================================================

# Répertoire racine du projet
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load .env file
load_dotenv(os.path.join(BASE_DIR, ".env"))

# Fichier de sortie : dataset QA au format JSONL
OUTPUT_FILE = os.path.join(BASE_DIR, "qa_dataset.jsonl")



# ── Clés API ──
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

# ── Modèles par provider ──
GROQ_MODEL = "llama-3.1-8b-instant"             # TPM élevé, tier gratuit généreux
GEMINI_MODEL = "gemini-2.0-flash"             # Backup

# ── Paramètres de génération LLM ──
MAX_TOKENS = 512          # Longueur max de la réponse
TEMPERATURE = 0.3         # Basse pour des réponses factuelles

# ── Rate limiting et retry ──
RATE_LIMIT_DELAY = 5.0    # Délai entre appels API (secondes) — Groq free TPM
MAX_RETRIES = 4           # Tentatives par question/provider
RETRY_BASE_DELAY = 20     # Délai initial en cas de 429 per-minute (secondes)
COOLDOWN_DURATION = 65    # Durée de cooldown d'un provider en quota (secondes)

# Nombre de questions à générer PAR DLG
QUESTIONS_PER_DLG = 6

# Mode test : limiter le nombre total de QA (None = tous)
MAX_QA = None  # Mettre ex. 10 pour tester

# Seed pour la reproductibilité
RANDOM_SEED = 42

# --- Mapping des 18 DLGs par domaine ---
DOMAINS = {
    "Cloud Infrastructure": ["DLG1", "DLG2", "DLG3", "DLG4", "DLG5", "DLG6"],
    "Customer Service":     ["DLG7", "DLG8", "DLG9", "DLG10", "DLG11", "DLG12"],
    "Operation Analysis":   ["DLG13", "DLG14", "DLG15", "DLG16", "DLG17", "DLG18"],
}

# Échelle de chaque DLG (données réelles du challenge)
SCALE = {
    "DLG1": "Small",   "DLG2": "Small",   "DLG3": "Small",   "DLG4": "Small",
    "DLG5": "Medium",  "DLG6": "Large",
    "DLG7": "Small",   "DLG8": "Small",   "DLG9": "Small",
    "DLG10": "Medium", "DLG11": "Medium", "DLG12": "Medium",
    "DLG13": "Medium", "DLG14": "Small",  "DLG15": "Small",
    "DLG16": "Medium", "DLG17": "Small",  "DLG18": "Large",
}

# ── Vocabulaire métier Faker par domaine ──
# Noms de tables réalistes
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

# Noms de champs (colonnes) réalistes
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

# Noms de jobs ETL réalistes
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
# MULTI-LLM PROVIDER MANAGER
# ========================================================================

class LLMProvider:
    """
    Représente un provider LLM avec son état (actif/cooldown).
    
    Chaque provider peut être temporairement désactivé quand il
    atteint son quota (429). Après COOLDOWN_DURATION secondes,
    il est automatiquement réactivé.
    """
    def __init__(self, name, model, api_key):
        self.name = name              # "groq" ou "gemini"
        self.model = model            # Nom du modèle
        self.api_key = api_key        # Clé API
        self.active = True            # Provider disponible ?
        self.cooldown_until = 0       # Timestamp de fin de cooldown
        self.call_count = 0           # Nombre d'appels réussis
        self.error_count = 0          # Nombre d'erreurs
        self.total_tokens = 0         # Tokens consommés

    def is_available(self):
        """Vérifie si le provider est disponible (actif ou cooldown expiré)."""
        if self.active:
            return True
        # Vérifier si le cooldown est terminé
        if time.time() >= self.cooldown_until:
            self.active = True
            print(f"    ℹ {self.name} réactivé après cooldown.")
            return True
        return False

    def set_cooldown(self, duration=COOLDOWN_DURATION):
        """Met le provider en cooldown temporaire."""
        self.active = False
        self.cooldown_until = time.time() + duration
        remaining = int(self.cooldown_until - time.time())
        print(f"    ⏸ {self.name} → cooldown {remaining}s (quota atteint)")

    def __repr__(self):
        status = "✓" if self.is_available() else "⏸"
        return f"[{status}] {self.name}/{self.model} (calls={self.call_count}, err={self.error_count})"


class MultiLLMManager:
    """
    Gestionnaire multi-LLM avec rotation round-robin et failover.
    
    Stratégie :
      1. Alterne entre les providers à chaque appel (round-robin)
      2. Si un provider retourne 429, il est mis en cooldown
      3. Le provider suivant prend le relais automatiquement
      4. Si TOUS les providers sont en cooldown, attend le plus court
    """
    def __init__(self):
        self.providers = []
        self.current_index = 0

    def add_provider(self, provider):
        """Ajoute un provider LLM."""
        self.providers.append(provider)

    def get_next_provider(self):
        """
        Retourne le prochain provider disponible (round-robin).
        Si aucun n'est disponible, attend le cooldown le plus court.
        
        Returns:
            LLMProvider: Provider prêt à être utilisé.
        """
        # Essayer chaque provider en round-robin
        for _ in range(len(self.providers)):
            provider = self.providers[self.current_index]
            self.current_index = (self.current_index + 1) % len(self.providers)
            if provider.is_available():
                return provider

        # Tous en cooldown → attendre le plus court
        min_wait = min(p.cooldown_until - time.time() for p in self.providers)
        wait_secs = max(1, int(min_wait) + 1)
        print(f"\n    ⏳ Tous les providers en cooldown. Attente {wait_secs}s...")
        time.sleep(wait_secs)

        # Réessayer
        for p in self.providers:
            if p.is_available():
                return p

        # Forcer la réactivation du premier
        self.providers[0].active = True
        return self.providers[0]

    def get_stats(self):
        """Retourne les statistiques de tous les providers."""
        stats = {}
        for p in self.providers:
            stats[p.name] = {
                "model": p.model,
                "calls": p.call_count,
                "errors": p.error_count,
                "tokens": p.total_tokens,
            }
        return stats

    def print_status(self):
        """Affiche l'état de tous les providers."""
        for p in self.providers:
            print(f"      {p}")


# ========================================================================
# UTILITAIRES
# ========================================================================

def get_domain(dlg_name):
    """Retourne le domaine applicatif d'un DLG."""
    for domain, dlg_list in DOMAINS.items():
        if dlg_name in dlg_list:
            return domain
    return "Unknown"


# ========================================================================
# VÉRIFICATION DES PRÉ-REQUIS
# ========================================================================

def check_prerequisites():
    """
    Vérifie que toutes les dépendances et données sont disponibles :
      1. Package google-generativeai installé
      2. Package groq installé
      3. Package faker installé
      4. Clés API configurées
      5. Dossiers Node/ et Edge/ avec les 18 fichiers DLG

    Returns:
        bool: True si tout est OK (au moins 1 provider disponible).
    """
    print("\n  [PRÉ-REQUIS] Vérification...")
    providers_ok = 0

    # 1. groq
    try:
        import groq
        print("    ✓ groq installé")
        if GROQ_API_KEY:
            masked = GROQ_API_KEY[:8] + "..." + GROQ_API_KEY[-4:]
            print(f"    ✓ Clé Groq : {masked}")
            providers_ok += 1
        else:
            print("    ⚠ Clé Groq non configurée")
    except ImportError:
        print("    ⚠ groq NON installé (pip install groq)")

    # 2. google-generativeai
    try:
        import google.generativeai
        print("    ✓ google-generativeai installé")
        if GEMINI_API_KEY:
            masked = GEMINI_API_KEY[:8] + "..." + GEMINI_API_KEY[-4:]
            print(f"    ✓ Clé Gemini : {masked}")
            providers_ok += 1
        else:
            print("    ⚠ Clé Gemini non configurée")
    except ImportError:
        print("    ⚠ google-generativeai NON installé (pip install google-generativeai)")

    # 3. faker
    try:
        from faker import Faker as _F
        print("    ✓ faker installé")
    except ImportError:
        print("    ✗ faker NON installé → pip install faker")
        return False

    # 4. Données (Node/ et Edge/)
    node_dir = os.path.join(BASE_DIR, "Node")
    edge_dir = os.path.join(BASE_DIR, "Edge")
    data_ok = True

    if not os.path.isdir(node_dir):
        print(f"    ✗ Dossier Node/ introuvable : {node_dir}")
        data_ok = False
    if not os.path.isdir(edge_dir):
        print(f"    ✗ Dossier Edge/ introuvable : {edge_dir}")
        data_ok = False

    if data_ok:
        found = 0
        for i in range(1, 19):
            nf = os.path.join(node_dir, f"DLG{i}-node.json")
            ef = os.path.join(edge_dir, f"DLG{i}-edge.json")
            if os.path.isfile(nf) and os.path.isfile(ef):
                found += 1
        print(f"    ✓ Fichiers DLG : {found}/18 complets")

    print(f"    ✓ Providers LLM disponibles : {providers_ok}")
    if providers_ok == 0:
        print("    ✗ Aucun provider LLM configuré !")
        return False

    print("    ✓ Tous les pré-requis satisfaits.\n")
    return True


# ========================================================================
# CHARGEMENT DES GRAPHES RÉELS
# ========================================================================

def load_graph(dlg_name):
    """
    Charge un DLG depuis ses fichiers JSON et construit un DiGraph NetworkX.

    Chaque nœud → attribut 'asset_type' (Data Field / Data Table / Data Job).
    Chaque arête → attribut 'relation_type' (PARENT_CHILD / DATA_FLOW).

    Args:
        dlg_name (str): Identifiant du DLG, ex. "DLG1".

    Returns:
        nx.DiGraph ou None si les fichiers sont manquants/vides.
    """
    node_path = os.path.join(BASE_DIR, "Node", f"{dlg_name}-node.json")
    edge_path = os.path.join(BASE_DIR, "Edge", f"{dlg_name}-edge.json")

    # --- Vérification d'existence ---
    if not os.path.isfile(node_path):
        print(f"    ✗ Fichier introuvable : {node_path}")
        return None
    if not os.path.isfile(edge_path):
        print(f"    ✗ Fichier introuvable : {edge_path}")
        return None

    # --- Chargement JSON (gestion du format imbriqué) ---
    with open(node_path, 'r', encoding='utf-8') as f:
        raw = json.load(f)
    nodes = raw.get("nodes", []) if isinstance(raw, dict) else raw

    with open(edge_path, 'r', encoding='utf-8') as f:
        raw = json.load(f)
    edges = raw.get("edges", []) if isinstance(raw, dict) else raw

    # --- Validation des données ---
    if not nodes or not edges:
        print(f"    ⚠ {dlg_name} : données vides (nodes={len(nodes)}, edges={len(edges)})")
        return None

    # --- Construction du graphe dirigé ---
    G = nx.DiGraph()
    for n in nodes:
        G.add_node(n["asset_id"], asset_type=n.get("asset_type", "Unknown"))
    for e in edges:
        G.add_edge(e["source"], e["target"],
                    relation_type=e.get("relation_type", "Unknown"))
    return G


# ========================================================================
# FAKER — Attribution de noms réalistes aux assets du graphe
# ========================================================================

def assign_faker_names(G, domain):
    """
    Attribue des noms lisibles et métier à chaque nœud du graphe
    en utilisant le vocabulaire Faker du domaine.

    Stratégie :
      - Data Table → nom de table métier (ex: "vm_instances")
      - Data Job   → nom de job ETL (ex: "sync_vm_metadata")
      - Data Field → nom de colonne (ex: "instance_id")

    Les noms sont stockés dans l'attribut 'faker_name' du nœud
    et retournés dans un dictionnaire {asset_id: faker_name}.

    Args:
        G (nx.DiGraph): Le graphe DLG.
        domain (str): Domaine applicatif.

    Returns:
        dict: Mapping {asset_id: faker_name}.
    """
    table_names = list(DOMAIN_TABLE_PREFIXES.get(domain, ["table"]))
    field_names = list(DOMAIN_FIELD_NAMES.get(domain, ["field"]))
    job_names = list(DOMAIN_JOB_NAMES.get(domain, ["etl_job"]))

    # Compteurs pour garantir l'unicité des noms
    table_ctr = 0
    field_ctr = 0
    job_ctr = 0
    name_map = {}

    for node_id in G.nodes():
        asset_type = G.nodes[node_id].get("asset_type", "Unknown")

        if asset_type == "Data Table":
            base = table_names[table_ctr % len(table_names)]
            suffix = f"_{table_ctr // len(table_names)}" if table_ctr >= len(table_names) else ""
            name = f"{base}{suffix}"
            table_ctr += 1

        elif asset_type == "Data Job":
            base = job_names[job_ctr % len(job_names)]
            suffix = f"_{job_ctr // len(job_names)}" if job_ctr >= len(job_names) else ""
            name = f"{base}{suffix}"
            job_ctr += 1

        elif asset_type == "Data Field":
            base = field_names[field_ctr % len(field_names)]
            suffix = f"_{field_ctr // len(field_names)}" if field_ctr >= len(field_names) else ""
            name = f"{base}{suffix}"
            field_ctr += 1

        else:
            name = f"asset_{node_id[:8]}"

        name_map[node_id] = name
        G.nodes[node_id]["faker_name"] = name

    return name_map


# ========================================================================
# CONSTRUCTION DU CONTEXTE TEXTUEL (graphe réel + noms Faker)
# ========================================================================

def build_global_context(G, dlg_name, domain, name_map):
    """
    Construit un contexte textuel structuré pour un DLG complet,
    combinant la structure RÉELLE du graphe et les noms Faker.

    Contient :
      - En-tête (DLG, domaine, échelle, métriques)
      - Inventaire des tables avec leurs champs (PARENT_CHILD)
      - Jobs ETL et leurs flux (DATA_FLOW)
      - Chemins de data flow de bout en bout

    Args:
        G (nx.DiGraph): Le graphe DLG enrichi.
        dlg_name (str): Identifiant du DLG.
        domain (str): Domaine applicatif.
        name_map (dict): Mapping {asset_id: faker_name}.

    Returns:
        str: Contexte textuel structuré.
    """
    scale = SCALE.get(dlg_name, "Unknown")

    # --- Classification des nœuds ---
    tables = [n for n in G.nodes() if G.nodes[n].get("asset_type") == "Data Table"]
    jobs = [n for n in G.nodes() if G.nodes[n].get("asset_type") == "Data Job"]
    fields = [n for n in G.nodes() if G.nodes[n].get("asset_type") == "Data Field"]

    # --- Classification des arêtes ---
    pc_edges = [(u, v) for u, v, d in G.edges(data=True)
                if d.get("relation_type") == "PARENT_CHILD"]
    df_edges = [(u, v) for u, v, d in G.edges(data=True)
                if d.get("relation_type") == "DATA_FLOW"]

    # --- Métriques topologiques ---
    is_dag = nx.is_directed_acyclic_graph(G)
    wcc = nx.number_weakly_connected_components(G)
    density = nx.density(G)

    lines = []

    # === EN-TÊTE ===
    lines.append(f"=== Data Lineage Graph: {dlg_name} ===")
    lines.append(f"Domain: {domain}")
    lines.append(f"Scale: {scale}")
    lines.append(f"Total Nodes: {G.number_of_nodes()} | Total Edges: {G.number_of_edges()}")
    lines.append(f"Data Tables: {len(tables)} | Data Jobs: {len(jobs)} | Data Fields: {len(fields)}")
    lines.append(f"PARENT_CHILD: {len(pc_edges)} | DATA_FLOW: {len(df_edges)}")
    lines.append(f"Density: {density:.6f} | DAG: {'Yes' if is_dag else 'No (cycles detected)'}")
    lines.append(f"Weakly Connected Components: {wcc}")
    lines.append("")

    # === TABLES ET LEURS CHAMPS ===
    lines.append("--- Tables and their Fields ---")
    tables_sorted = sorted(tables, key=lambda t: G.out_degree(t), reverse=True)
    max_shown = min(15, len(tables_sorted))

    for table_id in tables_sorted[:max_shown]:
        tname = name_map.get(table_id, table_id[:12])
        out_deg = G.out_degree(table_id)
        in_deg = G.in_degree(table_id)

        # Enfants via PARENT_CHILD
        child_fields = []
        for succ in G.successors(table_id):
            if G.edges[table_id, succ].get("relation_type") == "PARENT_CHILD":
                child_fields.append(name_map.get(succ, succ[:12]))

        # Parents
        parents_info = []
        for pred in G.predecessors(table_id):
            pname = name_map.get(pred, pred[:12])
            ptype = G.nodes[pred].get("asset_type", "?")
            rtype = G.edges[pred, table_id].get("relation_type", "?")
            parents_info.append(f"{ptype} '{pname}' via {rtype}")

        lines.append(f"\n  Table: {tname} (in={in_deg}, out={out_deg})")
        if parents_info:
            for p in parents_info[:5]:
                lines.append(f"    ← from {p}")
        if child_fields:
            shown = child_fields[:10]
            lines.append(f"    → {len(child_fields)} fields: {', '.join(shown)}")
            if len(child_fields) > 10:
                lines.append(f"      ... +{len(child_fields) - 10} more fields")

    if len(tables_sorted) > max_shown:
        lines.append(f"\n  ... +{len(tables_sorted) - max_shown} more tables")
    lines.append("")

    # === DATA JOBS ===
    if jobs:
        lines.append("--- Data Jobs (ETL Processes) ---")
        jobs_sorted = sorted(jobs, key=lambda j: G.degree(j), reverse=True)
        for job_id in jobs_sorted[:10]:
            jname = name_map.get(job_id, job_id[:12])
            sources = []
            targets = []
            for pred in G.predecessors(job_id):
                sources.append((name_map.get(pred, pred[:12]),
                                G.nodes[pred].get("asset_type", "?"),
                                G.edges[pred, job_id].get("relation_type", "?")))
            for succ in G.successors(job_id):
                targets.append((name_map.get(succ, succ[:12]),
                                G.nodes[succ].get("asset_type", "?"),
                                G.edges[job_id, succ].get("relation_type", "?")))

            lines.append(f"\n  Job: {jname} (degree={G.degree(job_id)})")
            for sn, st, rt in sources[:5]:
                lines.append(f"    ← reads {st} '{sn}' ({rt})")
            for tn, tt, rt in targets[:5]:
                lines.append(f"    → writes {tt} '{tn}' ({rt})")
        lines.append("")

    # === DATA FLOW PATHS ===
    if df_edges:
        lines.append("--- Data Flow Paths ---")
        flow_g = nx.DiGraph(df_edges)
        srcs = [n for n in flow_g if flow_g.in_degree(n) == 0]
        sinks = [n for n in flow_g if flow_g.out_degree(n) == 0]
        lines.append(f"  Sources: {len(srcs)} | Sinks: {len(sinks)}")

        path_count = 0
        for s in srcs[:5]:
            for t in sinks[:5]:
                try:
                    for path in nx.all_simple_paths(flow_g, s, t, cutoff=4):
                        desc = " → ".join(
                            f"{G.nodes[n].get('asset_type','?')}('{name_map.get(n, n[:8])}')"
                            for n in path
                        )
                        lines.append(f"  {desc}")
                        path_count += 1
                        if path_count >= 5:
                            break
                except nx.NetworkXNoPath:
                    pass
                if path_count >= 5:
                    break
            if path_count >= 5:
                break
        lines.append("")

    return "\n".join(lines)


def build_subgraph_context(G, query_node_id, dlg_name, domain, name_map, k_hops=2):
    """
    Construit un contexte textuel centré sur un nœud spécifique
    (sous-graphe k-hop bidirectionnel), enrichi avec les noms Faker.

    Args:
        G (nx.DiGraph): Le graphe DLG complet.
        query_node_id (str): L'asset_id du nœud central.
        dlg_name (str): Identifiant du DLG.
        domain (str): Domaine applicatif.
        name_map (dict): Mapping {asset_id: faker_name}.
        k_hops (int): Rayon d'exploration (upstream + downstream).

    Returns:
        str: Contexte textuel du sous-graphe, ou None si nœud absent.
    """
    if query_node_id not in G:
        return None

    # --- BFS bidirectionnel ---
    neighborhood = {query_node_id}
    # En aval (successeurs)
    frontier = {query_node_id}
    for _ in range(k_hops):
        nxt = set()
        for n in frontier:
            for s in G.successors(n):
                if s not in neighborhood:
                    neighborhood.add(s)
                    nxt.add(s)
        frontier = nxt
    # En amont (prédécesseurs)
    frontier = {query_node_id}
    for _ in range(k_hops):
        nxt = set()
        for n in frontier:
            for p in G.predecessors(n):
                if p not in neighborhood:
                    neighborhood.add(p)
                    nxt.add(p)
        frontier = nxt

    # Sécurité : limiter à 200 nœuds max
    if len(neighborhood) > 200:
        limited = sorted(neighborhood)[:200]
        if query_node_id not in limited:
            limited[0] = query_node_id
        neighborhood = set(limited)

    sub = G.subgraph(neighborhood)
    qname = name_map.get(query_node_id, query_node_id[:12])
    qtype = G.nodes[query_node_id].get("asset_type", "Unknown")

    lines = []
    lines.append(f"=== Subgraph Context: {dlg_name} — {domain} ===")
    lines.append(f"Center Node: {qtype} '{qname}'")
    lines.append(f"Subgraph: {sub.number_of_nodes()} nodes, {sub.number_of_edges()} edges")
    lines.append("")

    # Décrire chaque relation du sous-graphe
    for u, v, d in sub.edges(data=True):
        un = name_map.get(u, u[:12])
        vn = name_map.get(v, v[:12])
        ut = sub.nodes[u].get("asset_type", "?")
        vt = sub.nodes[v].get("asset_type", "?")
        rt = d.get("relation_type", "?")
        lines.append(f"  {ut} '{un}' --[{rt}]--> {vt} '{vn}'")

    return "\n".join(lines)


# ========================================================================
# GÉNÉRATION DE QUESTIONS — Faker + contexte réel du graphe
# ========================================================================

def generate_questions_for_dlg(G, dlg_name, domain, name_map, num_questions=QUESTIONS_PER_DLG):
    """
    Génère des questions variées et réalistes pour un DLG,
    en utilisant les VRAIES données du graphe + noms Faker.

    6 catégories de questions :
      1. structure      — métriques globales, topologie
      2. topology       — densité, composantes connexes
      3. table_lineage  — champs d'une table spécifique
      4. data_flow      — jobs ETL, transformations
      5. impact         — analyse d'impact si un asset change
      6. domain         — question métier propre au domaine

    Args:
        G (nx.DiGraph): Le graphe DLG enrichi.
        dlg_name (str): Identifiant du DLG.
        domain (str): Domaine applicatif.
        name_map (dict): Mapping {asset_id: faker_name}.
        num_questions (int): Nombre de questions à générer.

    Returns:
        list[dict]: Chaque dict contient {question, context, category}.
    """
    is_dag = nx.is_directed_acyclic_graph(G)

    tables = [n for n in G.nodes() if G.nodes[n].get("asset_type") == "Data Table"]
    jobs = [n for n in G.nodes() if G.nodes[n].get("asset_type") == "Data Job"]

    # Contexte global du DLG
    global_ctx = build_global_context(G, dlg_name, domain, name_map)

    qa_list = []

    # ── 1. Structure globale ──
    qa_list.append({
        "category": "structure",
        "context": global_ctx,
        "question": (
            f"Describe the overall structure of the {dlg_name} data lineage graph "
            f"in the {domain} domain. How many tables, fields, and jobs does it contain? "
            f"Is it a DAG?"
        ),
    })

    # ── 2. Topologie ──
    qa_list.append({
        "category": "topology",
        "context": global_ctx,
        "question": (
            f"What is the density and connectivity of {dlg_name}? "
            f"How many weakly connected components does it have? "
            f"What does this tell us about the data ecosystem?"
        ),
    })

    # ── 3. Lineage d'une table (hub) ──
    if tables:
        hub = max(tables, key=lambda t: G.out_degree(t))
        hub_name = name_map.get(hub, hub[:12])
        sub_ctx = build_subgraph_context(G, hub, dlg_name, domain, name_map)
        qa_list.append({
            "category": "table_lineage",
            "context": sub_ctx or global_ctx,
            "question": (
                f"What is the lineage of the table '{hub_name}' in {dlg_name}? "
                f"List its fields and describe any data flows it participates in."
            ),
        })

    # ── 4. Data Flow / ETL Job ──
    if jobs:
        top_job = max(jobs, key=lambda j: G.degree(j))
        job_name = name_map.get(top_job, top_job[:12])
        job_ctx = build_subgraph_context(G, top_job, dlg_name, domain, name_map)
        qa_list.append({
            "category": "data_flow",
            "context": job_ctx or global_ctx,
            "question": (
                f"Describe the ETL job '{job_name}' in {dlg_name}. "
                f"What data sources does it read from and what targets does it write to? "
                f"Trace the complete data flow path."
            ),
        })

    # ── 5. Impact analysis ──
    if tables:
        impact_table = random.choice(tables)
        impact_name = name_map.get(impact_table, impact_table[:12])
        qa_list.append({
            "category": "impact",
            "context": global_ctx,
            "question": (
                f"If the table '{impact_name}' in {dlg_name} is modified or deleted, "
                f"what downstream assets would be affected? "
                f"Describe the potential impact on the data pipeline."
            ),
        })

    # ── 6. Qualité / DAG ──
    if not is_dag:
        qa_list.append({
            "category": "quality",
            "context": global_ctx,
            "question": (
                f"{dlg_name} contains cycles in its data lineage. "
                f"What are the implications of circular dependencies? "
                f"How could this affect data quality and processing order?"
            ),
        })
    else:
        qa_list.append({
            "category": "quality",
            "context": global_ctx,
            "question": (
                f"{dlg_name} is a DAG (directed acyclic graph). "
                f"Why is the DAG property important for data lineage? "
                f"What guarantees does it provide for data processing?"
            ),
        })

    # ── 7. Question métier spécifique au domaine ──
    domain_qs = {
        "Cloud Infrastructure": [
            f"In {dlg_name}, how are VM instances and storage resources connected? "
            f"Describe the data dependencies in the cloud infrastructure.",
            f"What monitoring and logging data flows exist in {dlg_name}? "
            f"How is billing data aggregated across cloud services?",
        ],
        "Customer Service": [
            f"In {dlg_name}, how is customer ticket data processed? "
            f"Trace the flow from ticket creation to resolution metrics.",
            f"What data transformations exist between customer profiles "
            f"and agent performance metrics in {dlg_name}?",
        ],
        "Operation Analysis": [
            f"In {dlg_name}, how is production output data collected and "
            f"transformed into KPI metrics? Describe the data pipeline.",
            f"What is the relationship between inventory data and "
            f"quality control metrics in {dlg_name}?",
        ],
    }
    dq = domain_qs.get(domain, [])
    if dq:
        qa_list.append({
            "category": "domain",
            "context": global_ctx,
            "question": random.choice(dq),
        })

    # Mélanger et limiter
    random.shuffle(qa_list)
    return qa_list[:num_questions]


# ========================================================================
# APPELS API — Fonctions par provider
# ========================================================================

def call_groq(context, question, domain, dlg_name, provider):
    """
    Appelle l'API Groq (LLaMA 3.3 70B) pour générer une réponse.

    Args:
        context (str): Contexte textuel du graphe.
        question (str): Question à poser.
        domain (str): Domaine applicatif.
        dlg_name (str): Identifiant du DLG.
        provider (LLMProvider): Instance du provider Groq.

    Returns:
        dict: {"answer": str, "model": str, "provider": str, "tokens": int} ou None.
    """
    from groq import Groq

    client = Groq(api_key=provider.api_key)

    system_prompt = (
        f"You are a Data Lineage Expert AI assistant specialized in {domain}. "
        f"You analyze data lineage graphs to answer questions about data flows, "
        f"relationships, and dependencies in enterprise data systems. "
        f"You are analyzing {dlg_name}.\n\n"
        f"Rules:\n"
        f"- Base your answer STRICTLY on the provided context.\n"
        f"- Mention specific asset names, types (Data Table, Data Job, Data Field) "
        f"and relationship types (PARENT_CHILD, DATA_FLOW) when relevant.\n"
        f"- Be concise but thorough.\n"
        f"- If information is not in the context, say so explicitly."
    )

    # Limiter la taille du contexte pour Groq (limite TPM stricte)
    max_ctx_chars = 3000
    if len(context) > max_ctx_chars:
        context = context[:max_ctx_chars] + "\n... [context truncated]"

    user_prompt = (
        f"### CONTEXT ###\n{context}\n\n"
        f"### QUESTION ###\n{question}\n\n"
        f"### ANSWER ###"
    )

    # Retry interne pour les 429 par-minute (courte attente)
    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=provider.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=MAX_TOKENS,
                temperature=TEMPERATURE,
                top_p=0.95,
            )

            answer = response.choices[0].message.content.strip()
            total_tokens = 0
            if response.usage:
                total_tokens = response.usage.prompt_tokens + response.usage.completion_tokens

            return {
                "answer": answer,
                "model": provider.model,
                "provider": provider.name,
                "tokens": total_tokens,
            }

        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "rate_limit" in err_str.lower():
                # Retry court pour les limites par-minute
                wait = RETRY_BASE_DELAY * (attempt + 1)  # 20s, 40s, 60s, 80s
                if attempt < MAX_RETRIES - 1:
                    print(f" [groq 429, wait {wait}s]", end="", flush=True)
                    time.sleep(wait)
                    continue
                else:
                    # Épuisement après tous les essais → fallback
                    raise RateLimitError(provider.name, err_str)
            else:
                raise


def call_gemini(context, question, domain, dlg_name, provider):
    """
    Appelle l'API Google Gemini pour générer une réponse.

    Args:
        context (str): Contexte textuel du graphe.
        question (str): Question à poser.
        domain (str): Domaine applicatif.
        dlg_name (str): Identifiant du DLG.
        provider (LLMProvider): Instance du provider Gemini.

    Returns:
        dict: {"answer": str, "model": str, "provider": str, "tokens": int} ou None.
    """
    import google.generativeai as genai
    genai.configure(api_key=provider.api_key)

    system_prompt = (
        f"You are a Data Lineage Expert AI assistant specialized in {domain}. "
        f"You analyze data lineage graphs to answer questions about data flows, "
        f"relationships, and dependencies in enterprise data systems. "
        f"You are analyzing {dlg_name}.\n\n"
        f"Rules:\n"
        f"- Base your answer STRICTLY on the provided context.\n"
        f"- Mention specific asset names, types (Data Table, Data Job, Data Field) "
        f"and relationship types (PARENT_CHILD, DATA_FLOW) when relevant.\n"
        f"- Be concise but thorough.\n"
        f"- If information is not in the context, say so explicitly."
    )

    user_prompt = (
        f"### CONTEXT ###\n{context}\n\n"
        f"### QUESTION ###\n{question}\n\n"
        f"### ANSWER ###"
    )

    # Retry interne pour les 429 par-minute
    for attempt in range(MAX_RETRIES):
        try:
            model = genai.GenerativeModel(
                model_name=provider.model,
                system_instruction=system_prompt,
                generation_config=genai.GenerationConfig(
                    max_output_tokens=MAX_TOKENS,
                    temperature=TEMPERATURE,
                    top_p=0.95,
                ),
            )
            response = model.generate_content(user_prompt)
            answer = response.text.strip()

            # Comptage de tokens
            total_tokens = 0
            if hasattr(response, 'usage_metadata') and response.usage_metadata:
                total_tokens = (
                    getattr(response.usage_metadata, 'prompt_token_count', 0) +
                    getattr(response.usage_metadata, 'candidates_token_count', 0)
                )
            else:
                total_tokens = (len(system_prompt) + len(user_prompt) + len(answer)) // 4

            return {
                "answer": answer,
                "model": provider.model,
                "provider": provider.name,
                "tokens": total_tokens,
            }

        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "quota" in err_str.lower() or "rate" in err_str.lower():
                # Quota journalier épuisé (limit: 0) → pas la peine de retry
                if "limit: 0" in err_str or "exceeded" in err_str.lower():
                    raise RateLimitError(provider.name, err_str)
                wait = RETRY_BASE_DELAY * (attempt + 1)
                if attempt < MAX_RETRIES - 1:
                    print(f" [gemini 429, wait {wait}s]", end="", flush=True)
                    time.sleep(wait)
                    continue
                else:
                    raise RateLimitError(provider.name, err_str)
            else:
                raise


class RateLimitError(Exception):
    """Exception levée quand un provider atteint son rate limit (429)."""
    def __init__(self, provider_name, message):
        self.provider_name = provider_name
        super().__init__(f"[{provider_name}] Rate limit: {message}")


# ========================================================================
# APPEL LLM UNIFIÉ — avec rotation multi-provider
# ========================================================================

def call_llm(context, question, domain, dlg_name, llm_manager):
    """
    Appelle un LLM pour générer une réponse, avec rotation automatique
    entre les providers disponibles.

    Stratégie :
      1. Obtenir le prochain provider disponible (round-robin)
      2. Appeler l'API correspondante
      3. En cas de 429, mettre le provider en cooldown et essayer le suivant
      4. Répéter jusqu'à succès ou épuisement de tous les providers

    Args:
        context (str): Contexte textuel.
        question (str): Question à poser.
        domain (str): Domaine applicatif.
        dlg_name (str): Identifiant du DLG.
        llm_manager (MultiLLMManager): Gestionnaire multi-LLM.

    Returns:
        dict ou None: Résultat {answer, model, provider, tokens}.
    """
    # Dispatcher : nom → fonction d'appel
    call_functions = {
        "groq": call_groq,
        "gemini": call_gemini,
    }

    attempts = 0
    max_total_attempts = len(llm_manager.providers) * MAX_RETRIES

    while attempts < max_total_attempts:
        provider = llm_manager.get_next_provider()
        call_fn = call_functions.get(provider.name)

        if call_fn is None:
            print(f" [unknown provider: {provider.name}]", end="")
            attempts += 1
            continue

        try:
            result = call_fn(context, question, domain, dlg_name, provider)
            provider.call_count += 1
            provider.total_tokens += result.get("tokens", 0)
            return result

        except RateLimitError as rle:
            # Mettre ce provider en cooldown
            provider.error_count += 1
            provider.set_cooldown(COOLDOWN_DURATION)
            attempts += 1
            print(f" [→ fallback]", end="", flush=True)
            # Petit délai avant de retenter avec un autre provider
            time.sleep(2)
            continue

        except Exception as e:
            provider.error_count += 1
            err_msg = str(e)[:100].replace('\n', ' ')
            print(f" [erreur {provider.name}: {err_msg}]", end="", flush=True)
            attempts += 1
            time.sleep(RATE_LIMIT_DELAY)
            continue

    # Tous les providers ont échoué
    print(" [✗ tous les providers ont échoué]", end="")
    return None


# ========================================================================
# PIPELINE PRINCIPAL
# ========================================================================

def generate_dataset():
    """
    Pipeline de génération du dataset QA complet avec rotation multi-LLM.

      Pour chaque DLG (1 → 18) :
        1. Charger le graphe réel (Node/ + Edge/)
        2. Attribuer des noms Faker contextuels au domaine
        3. Construire les contextes textuels (graphe réel + Faker)
        4. Générer 6 questions variées (6 catégories)
        5. Envoyer chaque (context, question) au LLM suivant → réponse
        6. Sauvegarder en JSONL (écriture incrémentale)

    Rotation round-robin : Groq → Gemini → Groq → Gemini → ...
    Failover automatique si un provider atteint son quota.
    Supporte la reprise après interruption (skip des entrées existantes).

    Returns:
        tuple: (success_count, error_count, skip_count, total_tokens, llm_manager)
    """
    # Initialiser Faker + random avec seed
    fake = Faker()
    Faker.seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)

    # ── Initialiser les providers LLM ──
    llm_manager = MultiLLMManager()

    # Provider 1 : Groq (prioritaire — plus rapide, quota généreux)
    if GROQ_API_KEY:
        llm_manager.add_provider(LLMProvider("groq", GROQ_MODEL, GROQ_API_KEY))

    # Provider 2 : Gemini (backup)
    if GEMINI_API_KEY:
        llm_manager.add_provider(LLMProvider("gemini", GEMINI_MODEL, GEMINI_API_KEY))

    if not llm_manager.providers:
        print("    ✗ Aucun provider LLM configuré !")
        return 0, 0, 0, 0, llm_manager

    print(f"  Providers LLM actifs :")
    llm_manager.print_status()
    print()

    # Liste ordonnée des 18 DLGs
    all_dlgs = []
    for domain, dlg_list in DOMAINS.items():
        for dlg in dlg_list:
            all_dlgs.append((dlg, domain))
    all_dlgs.sort(key=lambda x: int(x[0].replace("DLG", "")))

    total_qa = len(all_dlgs) * QUESTIONS_PER_DLG
    print(f"  DLGs à traiter : {len(all_dlgs)}")
    print(f"  Questions/DLG  : {QUESTIONS_PER_DLG}")
    print(f"  Total QA estimé: {total_qa}")
    print(f"  Sortie         : {OUTPUT_FILE}\n")

    # Reprise : charger les entrées déjà traitées
    existing_ids = set()
    if os.path.isfile(OUTPUT_FILE):
        with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    entry = json.loads(line.strip())
                    key = f"{entry.get('dlg','')}-{entry.get('query_id','')}"
                    existing_ids.add(key)
                except json.JSONDecodeError:
                    pass
        if existing_ids:
            print(f"  ℹ Reprise : {len(existing_ids)} entrées déjà traitées.\n")

    success = 0
    errors = 0
    skipped = 0
    total_tokens = 0
    qa_counter = 0

    for dlg_name, domain in all_dlgs:
        print(f"\n{'─' * 60}")
        print(f"  {dlg_name} ({SCALE.get(dlg_name,'?')}) — {domain}")
        print(f"{'─' * 60}")

        # 1. Charger le graphe réel
        G = load_graph(dlg_name)
        if G is None:
            print(f"    ✗ {dlg_name} ignoré (chargement échoué).")
            errors += QUESTIONS_PER_DLG
            continue
        print(f"    ✓ Graphe : {G.number_of_nodes()} nœuds, {G.number_of_edges()} arêtes")

        # 2. Noms Faker contextuels
        name_map = assign_faker_names(G, domain)
        print(f"    ✓ Noms Faker : {len(name_map)} assets nommés")

        # 3. Générer les questions
        qa_items = generate_questions_for_dlg(G, dlg_name, domain, name_map)
        print(f"    ✓ {len(qa_items)} questions générées")

        # 4. Appeler le LLM (rotation) pour chaque question
        for qi, item in enumerate(qa_items):
            qa_counter += 1
            query_id = f"q{qi+1:02d}"
            entry_key = f"{dlg_name}-{query_id}"

            # Skip si déjà traité
            if entry_key in existing_ids:
                skipped += 1
                continue

            # Limite max ?
            if MAX_QA and success >= MAX_QA:
                print(f"\n  ⚠ Limite MAX_QA={MAX_QA} atteinte.")
                return success, errors, skipped, total_tokens, llm_manager

            print(f"    [{qa_counter}/{total_qa}] {dlg_name}-{query_id} ({item['category']})", end="")

            # Appel LLM avec rotation
            result = call_llm(item["context"], item["question"], domain, dlg_name, llm_manager)

            if result is None:
                errors += 1
                print(" — ✗ erreur")
                time.sleep(RATE_LIMIT_DELAY * 2)
                continue

            # Construire l'entrée
            qa_entry = {
                "dlg": dlg_name,
                "domain": domain,
                "scale": SCALE.get(dlg_name, "Unknown"),
                "query_id": query_id,
                "category": item["category"],
                "context": item["context"],
                "question": item["question"],
                "answer": result["answer"],
                "model": result["model"],
                "provider": result["provider"],
                "tokens": result["tokens"],
            }

            # Écriture incrémentale
            with open(OUTPUT_FILE, 'a', encoding='utf-8') as f:
                f.write(json.dumps(qa_entry, ensure_ascii=False) + "\n")

            success += 1
            total_tokens += result["tokens"]
            print(f" — ✓ {result['provider']}/{result['model']} ({result['tokens']} tok)")

            # Petit délai inter-requêtes
            time.sleep(RATE_LIMIT_DELAY)

    return success, errors, skipped, total_tokens, llm_manager





# ========================================================================
# STATISTIQUES
# ========================================================================

def print_dataset_stats():
    """Affiche des statistiques détaillées du dataset QA généré."""
    if not os.path.isfile(OUTPUT_FILE):
        print("    ✗ Dataset non trouvé.")
        return

    entries = []
    with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                entries.append(json.loads(line.strip()))
            except json.JSONDecodeError:
                pass

    if not entries:
        print("    ✗ Dataset vide.")
        return

    total = len(entries)
    total_tokens = sum(e.get("tokens", 0) for e in entries)
    avg_answer = sum(len(e.get("answer", "")) for e in entries) / total
    avg_context = sum(len(e.get("context", "")) for e in entries) / total

    print(f"\n  {'─' * 55}")
    print(f"  Statistiques du Dataset QA")
    print(f"  {'─' * 55}")
    print(f"    Total d'entrées QA       : {total}")
    print(f"    Tokens API consommés     : {total_tokens:,}")
    print(f"    Longueur moy. contexte   : {avg_context:,.0f} chars")
    print(f"    Longueur moy. réponse    : {avg_answer:,.0f} chars")

    # Par provider
    prov_counts = {}
    for e in entries:
        p = e.get("provider", e.get("model", "?"))
        prov_counts[p] = prov_counts.get(p, 0) + 1
    print(f"\n    Par provider LLM :")
    for p, c in sorted(prov_counts.items()):
        print(f"      {p:<25} : {c}")

    # Par domaine
    dom_counts = {}
    for e in entries:
        d = e.get("domain", "?")
        dom_counts[d] = dom_counts.get(d, 0) + 1
    print(f"\n    Par domaine :")
    for d, c in sorted(dom_counts.items()):
        print(f"      {d:<25} : {c}")

    # Par catégorie
    cat_counts = {}
    for e in entries:
        c = e.get("category", "?")
        cat_counts[c] = cat_counts.get(c, 0) + 1
    print(f"\n    Par catégorie :")
    for c, cnt in sorted(cat_counts.items()):
        print(f"      {c:<20} : {cnt}")

    # Par DLG
    dlg_counts = {}
    for e in entries:
        d = e.get("dlg", "?")
        dlg_counts[d] = dlg_counts.get(d, 0) + 1
    print(f"\n    Par DLG :")
    for d in sorted(dlg_counts.keys(), key=lambda x: int(x.replace("DLG", ""))):
        print(f"      {d:<8} : {dlg_counts[d]}")

    print(f"  {'─' * 55}")


# ========================================================================
# MAIN
# ========================================================================

def main():
    print("=" * 80)
    print("  PHASE 4 — Étape 1 : Génération du Dataset QA (Multi-LLM)")
    print("  Faker (contextes/questions) + Groq & Gemini (réponses)")
    print("=" * 80)

    # Vérification
    if not check_prerequisites():
        print("\n  ✗ Pré-requis non satisfaits. Arrêt.")
        sys.exit(1)

    # Info reprise
    if os.path.isfile(OUTPUT_FILE):
        with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
            existing = sum(1 for _ in f)
        print(f"  ℹ Dataset existant : {existing} entrées (reprise activée).\n")

    # Génération
    print(f"{'─' * 60}")
    print("  Faker → contextes & questions")
    print("  Groq (llama-3.3-70b) ↔ Gemini (flash) → réponses")
    print(f"{'─' * 60}\n")

    success, errors, skipped, tokens, llm_manager = generate_dataset()

    # Rapport
    print(f"\n{'─' * 60}")
    print(f"  Résultat :")
    print(f"    ✓ Réussies  : {success}")
    if skipped:
        print(f"    ⏭ Ignorées  : {skipped}")
    if errors:
        print(f"    ✗ Erreurs   : {errors}")
    print(f"    Tokens API  : {tokens:,}")

    # Stats par provider
    print(f"\n    Stats par provider :")
    for name, stats in llm_manager.get_stats().items():
        print(f"      {name:<10} : {stats['calls']} appels, "
              f"{stats['errors']} erreurs, {stats['tokens']:,} tokens "
              f"({stats['model']})")
    print(f"{'─' * 60}")

    # Stats
    if success > 0:
        print_dataset_stats()

    # Résumé
    print(f"\n{'=' * 80}")
    if success > 0:
        print("  DATASET QA — PRÊT")
    else:
        print("  DATASET QA — AUCUNE ENTRÉE GÉNÉRÉE")
    print(f"{'=' * 80}")
    print(f"  1. {OUTPUT_FILE}")
    print(f"     → context + question + answer (JSONL)")
    print(f"\n  Approche :")
    print(f"    • Contextes : 18 graphes réels + noms Faker par domaine")
    print(f"    • Questions : 6 catégories (structure, topology, lineage, flow, impact, domain)")
    print(f"    • Réponses  : Multi-LLM (Groq + Gemini) avec rotation et failover")
    print(f"{'=' * 80}")


if __name__ == "__main__":
    main()
